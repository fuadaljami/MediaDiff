use std::ffi::CStr;

#[test]
fn linked_ffmpeg_is_lgpl_without_gpl_or_nonfree() {
    let license = unsafe {
        let ptr = rsmpeg::ffi::avcodec_license();
        assert!(!ptr.is_null(), "avcodec_license() returned null");
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    };
    assert!(
        license.starts_with("LGPL"),
        "expected LGPL FFmpeg build (never GPL), got: {license}"
    );

    let config = unsafe {
        let ptr = rsmpeg::ffi::avcodec_configuration();
        assert!(!ptr.is_null(), "avcodec_configuration() returned null");
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    };
    assert!(
        !config.contains("--enable-gpl"),
        "FFmpeg build must NOT be configured with --enable-gpl: {config}"
    );
    assert!(
        !config.contains("--enable-nonfree"),
        "FFmpeg build must NOT be configured with --enable-nonfree: {config}"
    );
}
