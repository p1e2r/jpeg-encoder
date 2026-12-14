#![no_main]

//! Encodes small images with every color type and a fuzzer chosen set of options,
//! then decodes the result with zune-jpeg. Any panic, unexpected error or
//! undecodable / wrongly sized output is a bug.

use jpeg_encoder::*;
use libfuzzer_sys::fuzz_target;

const COLOR_TYPES: [(ColorType, usize); 9] = [
    (ColorType::Luma, 1),
    (ColorType::Rgb, 3),
    (ColorType::Rgba, 4),
    (ColorType::Bgr, 3),
    (ColorType::Bgra, 4),
    (ColorType::Ycbcr, 3),
    (ColorType::Cmyk, 4),
    (ColorType::CmykAsYcck, 4),
    (ColorType::Ycck, 4),
];

const SAMPLING: [SamplingFactor; 8] = [
    SamplingFactor::F_1_1,
    SamplingFactor::F_2_1,
    SamplingFactor::F_1_2,
    SamplingFactor::F_2_2,
    SamplingFactor::F_4_1,
    SamplingFactor::F_4_2,
    SamplingFactor::F_1_4,
    SamplingFactor::F_2_4,
];

fn table(sel: u8, data: &[u8]) -> QuantizationTableType {
    match sel % 10 {
        0 => QuantizationTableType::Default,
        1 => QuantizationTableType::Flat,
        2 => QuantizationTableType::CustomMsSsim,
        3 => QuantizationTableType::CustomPsnrHvs,
        4 => QuantizationTableType::ImageMagick,
        5 => QuantizationTableType::KleinSilversteinCarney,
        6 => QuantizationTableType::DentalXRays,
        7 => QuantizationTableType::VisualDetectionModel,
        8 => QuantizationTableType::ImprovedDetectionModel,
        _ => {
            let mut t = [1u16; 64];
            for (i, v) in t.iter_mut().enumerate() {
                *v = data.get(i).map_or(1, |&b| u16::from(b) * 3);
            }
            QuantizationTableType::Custom(Box::new(t))
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 12 {
        return;
    }
    let (cfg, rest) = data.split_at(12);

    let (color_type, bpp) = COLOR_TYPES[usize::from(cfg[0]) % COLOR_TYPES.len()];
    let width = u16::from(cfg[1] % 64) + 1;
    let height = u16::from(cfg[2] % 64) + 1;
    let quality = cfg[3];
    let sampling = SAMPLING[usize::from(cfg[4]) % SAMPLING.len()];
    let flags = cfg[5];
    let scans = cfg[6] % 63 + 2; // set_progressive_scans accepts 2..=64
    let restart = u16::from(cfg[7] % 8);
    let luma_table = cfg[8];
    let chroma_table = cfg[9];
    let meta = cfg[10];

    let size = usize::from(width) * usize::from(height) * bpp;
    let mut pixels = rest.get(..size.min(rest.len())).unwrap_or(&[]).to_vec();
    pixels.resize(size, cfg[11]);

    let progressive = flags & 1 != 0;
    let num_components = match color_type {
        ColorType::Luma => 1,
        ColorType::Cmyk | ColorType::CmykAsYcck | ColorType::Ycck => 4,
        _ => 3,
    };

    // zune-jpeg refuses files with more than 100 scans, which is a decoder limit,
    // not an encoder bug.
    if progressive && usize::from(scans) * num_components > 100 {
        return;
    }

    let mut out = Vec::new();
    let mut encoder = Encoder::new(&mut out, quality);
    encoder.set_sampling_factor(sampling);
    if progressive {
        // set_progressive_scans also turns progressive mode on.
        encoder.set_progressive_scans(scans);
    }
    encoder.set_restart_interval(restart);
    encoder.set_optimized_huffman_tables(flags & 2 != 0);
    if flags & 4 != 0 {
        encoder.set_chroma_subsampling_method(ChromaSubsamplingMethod::Average);
    }
    encoder.set_quantization_tables(
        table(luma_table, rest),
        table(chroma_table, rest.get(64..).unwrap_or(&[])),
    );

    // Metadata errors (too large, bad segment number) are expected and ignored.
    if meta & 1 != 0 {
        let _ = encoder.add_icc_profile(rest);
    }
    if meta & 2 != 0 {
        let _ = encoder.add_exif_metadata(rest);
    }
    if meta & 4 != 0 {
        let _ = encoder.add_app_segment(meta >> 4, rest.to_vec());
    }

    encoder
        .encode(&pixels, width, height, color_type)
        .expect("encoding valid input must succeed");

    let mut decoder = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(&out[..]));
    decoder.decode().expect("encoder output must decode");
    let info = decoder.info().expect("decoder info");
    assert_eq!((info.width, info.height), (width, height));
});
