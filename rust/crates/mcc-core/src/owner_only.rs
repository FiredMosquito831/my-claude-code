use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

/// Atomic staging suffix matching `config.atomic_json.ATOMIC_TEMP_SUFFIX`.
pub const ATOMIC_TEMP_SUFFIX: &str = ".fcc-tmp";

/// Windows SDDL template matching `config.owner_only.WINDOWS_OWNER_ONLY_SDDL`.
pub const WINDOWS_OWNER_ONLY_SDDL: &str = "D:P(A;;FA;;;{user})(A;;FA;;;SY)(A;;FA;;;BA)";

/// Formats the Windows owner-only SDDL string for a user SID.
pub fn format_owner_only_sddl(user_sid: &str) -> String {
    WINDOWS_OWNER_ONLY_SDDL.replace("{user}", user_sid)
}

/// Writes `content` to `path` atomically, restricting access to the owner before
/// writing a single byte. Returns whether the OS restriction succeeded.
pub fn write_owner_only_bytes(path: &Path, content: &[u8]) -> io::Result<bool> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let staged_name = format!(
        "{}{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        ATOMIC_TEMP_SUFFIX
    );
    let staged = path.with_file_name(staged_name);
    let _ = fs::remove_file(&staged);

    let restricted = match write_staged_restricted(&staged, content) {
        Ok(flag) => flag,
        Err(err) => {
            let _ = fs::remove_file(&staged);
            return Err(err);
        }
    };

    if let Err(err) = fs::rename(&staged, path) {
        let _ = fs::remove_file(&staged);
        return Err(err);
    }
    Ok(restricted)
}

fn write_staged_restricted(staged: &Path, content: &[u8]) -> io::Result<bool> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(staged)?;
    let restricted = restrict_staged(staged, &file);
    file.write_all(content)?;
    file.flush()?;
    Ok(restricted)
}

fn restrict_staged(staged: &Path, file: &fs::File) -> bool {
    #[cfg(windows)]
    {
        let _ = file;
        windows_owner_only(staged)
    }
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let _ = staged;
        unsafe { libc::fchmod(file.as_raw_fd(), 0o600) == 0 }
    }
}

/// Applies `WINDOWS_OWNER_ONLY_SDDL` to an existing file path on Windows.
/// Returns `false` on non-Windows or on any Win32 failure.
pub fn windows_owner_only(path: &Path) -> bool {
    #[cfg(windows)]
    {
        win32::apply_owner_only(path)
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;

    use super::format_owner_only_sddl;

    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_USER: i32 = 1;
    const SDDL_REVISION_1: u32 = 1;
    const SE_FILE_OBJECT: i32 = 1;
    const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;
    const PROTECTED_DACL_SECURITY_INFORMATION: u32 = 0x8000_0000;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn OpenProcessToken(
            process_handle: *mut c_void,
            desired_access: u32,
            token_handle: *mut *mut c_void,
        ) -> i32;
        fn GetTokenInformation(
            token_handle: *mut c_void,
            token_information_class: i32,
            token_information: *mut c_void,
            token_information_length: u32,
            return_length: *mut u32,
        ) -> i32;
        fn ConvertSidToStringSidW(sid: *mut c_void, string_sid: *mut *mut u16) -> i32;
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            string_security_descriptor: *const u16,
            string_sd_revision: u32,
            security_descriptor: *mut *mut c_void,
            security_descriptor_size: *mut u32,
        ) -> i32;
        fn GetSecurityDescriptorDacl(
            p_security_descriptor: *mut c_void,
            lpb_dacl_present: *mut i32,
            p_dacl: *mut *mut c_void,
            lpb_dacl_defaulted: *mut i32,
        ) -> i32;
        fn SetNamedSecurityInfoW(
            p_object_name: *const u16,
            object_type: i32,
            security_info: u32,
            psid_owner: *mut c_void,
            psid_group: *mut c_void,
            p_dacl: *mut c_void,
            p_sacl: *mut c_void,
        ) -> u32;
    }

    struct LocalMem(*mut c_void);

    impl Drop for LocalMem {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    LocalFree(self.0);
                }
            }
        }
    }

    struct HandleGuard(*mut c_void);

    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    fn current_user_sid_string() -> Option<String> {
        let mut token: *mut c_void = ptr::null_mut();
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0
            || token.is_null()
        {
            return None;
        }
        let _token_guard = HandleGuard(token);

        let mut needed: u32 = 0;
        unsafe {
            GetTokenInformation(token, TOKEN_USER, ptr::null_mut(), 0, &mut needed);
        }
        if needed == 0 {
            return None;
        }
        let mut buffer = vec![0u8; needed as usize];
        if unsafe {
            GetTokenInformation(
                token,
                TOKEN_USER,
                buffer.as_mut_ptr().cast::<c_void>(),
                needed,
                &mut needed,
            )
        } == 0
        {
            return None;
        }
        if buffer.len() < std::mem::size_of::<*mut c_void>() {
            return None;
        }
        let sid = unsafe { *(buffer.as_ptr().cast::<*mut c_void>()) };
        if sid.is_null() {
            return None;
        }
        let mut text_ptr: *mut u16 = ptr::null_mut();
        if unsafe { ConvertSidToStringSidW(sid, &mut text_ptr) } == 0 || text_ptr.is_null() {
            return None;
        }
        let _text_guard = LocalMem(text_ptr.cast::<c_void>());
        let mut len = 0usize;
        unsafe {
            while *text_ptr.add(len) != 0 {
                len += 1;
            }
            let slice = std::slice::from_raw_parts(text_ptr, len);
            Some(String::from_utf16_lossy(slice))
        }
    }

    pub fn apply_owner_only(path: &Path) -> bool {
        let Some(user_sid) = current_user_sid_string() else {
            return false;
        };
        let sddl = format_owner_only_sddl(&user_sid);
        let sddl_wide: Vec<u16> = sddl.encode_utf16().chain(std::iter::once(0)).collect();

        let mut sd: *mut c_void = ptr::null_mut();
        if unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl_wide.as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                ptr::null_mut(),
            )
        } == 0
            || sd.is_null()
        {
            return false;
        }
        let _sd_guard = LocalMem(sd);

        let mut present: i32 = 0;
        let mut dacl: *mut c_void = ptr::null_mut();
        let mut defaulted: i32 = 0;
        if unsafe { GetSecurityDescriptorDacl(sd, &mut present, &mut dacl, &mut defaulted) } == 0 {
            return false;
        }

        let path_wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();

        let rc = unsafe {
            SetNamedSecurityInfoW(
                path_wide.as_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                ptr::null_mut(),
                ptr::null_mut(),
                dacl,
                ptr::null_mut(),
            )
        };
        rc == 0
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn sddl_template_matches_python_constant() {
        assert_eq!(
            format_owner_only_sddl("S-1-5-21-1000"),
            "D:P(A;;FA;;;S-1-5-21-1000)(A;;FA;;;SY)(A;;FA;;;BA)"
        );
    }

    #[test]
    fn write_owner_only_bytes_writes_exact_bytes_and_cleans_staging() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mcc-owner-only-test-{uniq}"));
        let target = dir.join("secret.json");
        let payload = b"{\"secret\":\"ok\"}\n";

        let restricted = write_owner_only_bytes(&target, payload).expect("write owner-only");
        assert!(restricted);
        assert_eq!(fs::read(&target).unwrap(), payload);
        assert!(!dir.join("secret.json.fcc-tmp").exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&target).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
