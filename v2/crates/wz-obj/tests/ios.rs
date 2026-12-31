use wz_obj::{ObjectModule, ObjectOptions, write_object};
use wz_target::TargetSpec;

#[test]
fn macho_ios_build_version_identifies_the_device_platform() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let module = ObjectModule::new(target);
    let options = ObjectOptions {
        macho_platform: Some(2),
        macho_min_os: Some((16, 0, 0)),
        ..ObjectOptions::default()
    };
    let bytes = write_object(&target, &module, &options).unwrap();
    let command = [0x32_u32, 24, 2, 16 << 16, 0, 0];
    let expected = command.map(u32::to_le_bytes).concat();
    assert!(bytes.windows(expected.len()).any(|window| window == expected));
}
