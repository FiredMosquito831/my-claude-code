use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

/// `proper-lockfile` default directory suffix.
pub const LOCK_SUFFIX: &str = ".lock";

/// PID record Claude Code writes beside its refresh lock (MCC never creates it).
pub const CLAUDE_OWNER_RECORD_SUFFIX: &str = ".owner";

/// Error returned when a lock cannot be acquired within its waiting budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockBusy {
    pub path: PathBuf,
}

impl fmt::Display for LockBusy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} is held by a live owner", self.path.display())
    }
}

impl std::error::Error for LockBusy {}

/// Error returned during synchronous lock acquisition.
#[derive(Debug)]
pub enum LockError {
    Busy(LockBusy),
    Io(io::Error),
}

impl fmt::Display for LockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy(b) => b.fmt(f),
            Self::Io(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for LockError {}

impl From<io::Error> for LockError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// Retry, heartbeat, and staleness policy matching `providers.oauth_file_lock.LockTiming`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LockTiming {
    pub stale_seconds: f64,
    pub heartbeat_seconds: f64,
    pub retries: u32,
    pub retry_min_seconds: f64,
    pub retry_max_seconds: f64,
    pub backoff: bool,
    pub liveness_seconds: f64,
    pub liveness_poll_seconds: f64,
}

impl LockTiming {
    /// Wait before retry number `attempt` (1-based).
    pub fn retry_delay(&self, attempt: u32) -> f64 {
        if self.backoff {
            let exp = i32::try_from(attempt.saturating_sub(1)).unwrap_or(30);
            (self.retry_min_seconds * 2.0_f64.powi(exp)).min(self.retry_max_seconds)
        } else {
            let span = (self.retry_max_seconds - self.retry_min_seconds).max(0.0);
            self.retry_min_seconds + jitter_unit(attempt) * span
        }
    }
}

/// Claude Code 2.1.283 refresh lock timing (`stale: 60000`, `update: 5000`).
pub const REFRESH_LOCK_TIMING: LockTiming = LockTiming {
    stale_seconds: 60.0,
    heartbeat_seconds: 5.0,
    retries: 5,
    retry_min_seconds: 1.0,
    retry_max_seconds: 2.0,
    backoff: false,
    liveness_seconds: 7.5,
    liveness_poll_seconds: 0.5,
};

/// Claude Code `.storage-write` lock timing (`stale: 15000`).
pub const STORAGE_WRITE_LOCK_TIMING: LockTiming = LockTiming {
    stale_seconds: 15.0,
    heartbeat_seconds: 0.0,
    retries: 10,
    retry_min_seconds: 0.1,
    retry_max_seconds: 1.0,
    backoff: true,
    liveness_seconds: 0.0,
    liveness_poll_seconds: 0.5,
};

/// Returns the `proper-lockfile` lock directory path for `target`.
pub fn lock_dir_for(target: &Path) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(LOCK_SUFFIX);
    PathBuf::from(os)
}

/// A held `proper-lockfile` directory lock.
#[derive(Debug)]
pub struct HeldLock {
    pub path: PathBuf,
    pub waited: bool,
    pub compromised: bool,
    last_touch: Option<SystemTime>,
}

impl HeldLock {
    fn stamp_new(path: PathBuf, waited: bool) -> Self {
        let last_touch = fs::metadata(&path).and_then(|m| m.modified()).ok();
        Self {
            path,
            waited,
            compromised: false,
            last_touch,
        }
    }

    /// One heartbeat: proves the directory is still ours, then touches mtime.
    pub fn touch(&mut self) {
        let Ok(meta) = fs::metadata(&self.path) else {
            self.compromised = true;
            return;
        };
        let Ok(mtime) = meta.modified() else {
            self.compromised = true;
            return;
        };
        if let Some(prev) = self.last_touch
            && abs_duration_diff(mtime, prev) > Duration::from_secs(2)
        {
            self.compromised = true;
            return;
        }
        let now = SystemTime::now();
        if set_dir_mtime(&self.path, now).is_err() {
            self.compromised = true;
            return;
        }
        self.last_touch = Some(now);
    }

    /// Removes the lock directory. Safe to call twice.
    pub fn release(&self) {
        let _ = fs::remove_dir(&self.path);
    }
}

/// One non-blocking acquisition attempt: returns `Some(HeldLock)` or `None`.
pub fn try_acquire(lock_path: &Path, timing: &LockTiming) -> io::Result<Option<HeldLock>> {
    if let Some(parent) = lock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    if try_mkdir(lock_path, timing.stale_seconds) {
        return Ok(Some(HeldLock::stamp_new(lock_path.to_path_buf(), false)));
    }
    Ok(None)
}

/// Synchronous acquire matching `providers.oauth_file_lock.acquire_sync`.
pub fn acquire_sync(lock_path: &Path, timing: &LockTiming) -> Result<HeldLock, LockError> {
    if let Some(parent) = lock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    if try_mkdir(lock_path, timing.stale_seconds) {
        return Ok(HeldLock::stamp_new(lock_path.to_path_buf(), false));
    }
    for attempt in 1..=timing.retries {
        let delay = timing.retry_delay(attempt).max(0.0);
        thread::sleep(Duration::from_secs_f64(delay));
        if try_mkdir(lock_path, timing.stale_seconds) {
            return Ok(HeldLock::stamp_new(lock_path.to_path_buf(), true));
        }
    }
    if timing.liveness_seconds > 0.0 {
        let deadline = Instant::now() + Duration::from_secs_f64(timing.liveness_seconds);
        let poll = Duration::from_secs_f64(timing.liveness_poll_seconds.max(0.001));
        while Instant::now() < deadline {
            thread::sleep(poll);
            if try_mkdir(lock_path, timing.stale_seconds) {
                return Ok(HeldLock::stamp_new(lock_path.to_path_buf(), true));
            }
        }
    }
    Err(LockError::Busy(LockBusy {
        path: lock_path.to_path_buf(),
    }))
}

fn try_mkdir(lock_path: &Path, stale_seconds: f64) -> bool {
    match fs::create_dir(lock_path) {
        Ok(()) => return true,
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
        Err(_) => return false,
    }

    let meta = match fs::metadata(lock_path) {
        Ok(m) => m,
        Err(_) => {
            // Released between our mkdir and our stat: try once more.
            return fs::create_dir(lock_path).is_ok();
        }
    };

    let Ok(mtime) = meta.modified() else {
        return false;
    };
    let age_secs = SystemTime::now()
        .duration_since(mtime)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);

    if age_secs <= stale_seconds {
        return false;
    }

    if fs::remove_dir(lock_path).is_err() {
        // Lost the race to break it, or directory is not empty.
        return false;
    }

    fs::create_dir(lock_path).is_ok()
}

fn abs_duration_diff(a: SystemTime, b: SystemTime) -> Duration {
    a.duration_since(b).unwrap_or_else(|err| err.duration())
}

fn jitter_unit(salt: u32) -> f64 {
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let mut x =
        nanos ^ (std::process::id().wrapping_mul(0x9E37_79B9)) ^ salt.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    (x as f64) / (u32::MAX as f64)
}

/// Updates a directory's mtime (matching `os.utime(lock_path, (now, now))`).
pub fn set_dir_mtime(path: &Path, mtime: SystemTime) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        let handle = OpenOptions::new()
            .access_mode(FILE_WRITE_ATTRIBUTES)
            .share_mode(7)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)?;
        handle.set_modified(mtime)
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "interior nul"))?;
        let duration = mtime
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or(Duration::ZERO);
        let ts = libc::timespec {
            tv_sec: duration.as_secs() as libc::time_t,
            tv_nsec: duration.subsec_nanos() as libc::c_long,
        };
        let times = [ts, ts];
        let rc = unsafe { libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), times.as_ptr(), 0) };
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::UNIX_EPOCH;

    use super::*;

    #[test]
    fn proper_lockfile_protocol_acquire_stale_touch_release() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mcc-lock-test-{uniq}"));
        let target = dir.join("creds.json");
        let lock_path = lock_dir_for(&target);
        assert_eq!(lock_path, dir.join("creds.json.lock"));

        let timing = LockTiming {
            stale_seconds: 2.0,
            retries: 0,
            liveness_seconds: 0.0,
            ..REFRESH_LOCK_TIMING
        };

        let mut held = try_acquire(&lock_path, &timing)
            .expect("try_acquire")
            .expect("first acquire succeeds");
        assert!(lock_path.is_dir());
        assert!(!dir.join("creds.json.lock.owner").exists());

        // Second non-blocking attempt sees busy.
        assert!(
            try_acquire(&lock_path, &timing)
                .expect("second try")
                .is_none()
        );

        // Touch keeps lock valid.
        held.touch();
        assert!(!held.compromised);

        // External mtime tampering beyond 2s slack marks lock compromised.
        let old = SystemTime::now() - Duration::from_secs(10);
        set_dir_mtime(&lock_path, old).expect("backdate mtime");
        held.touch();
        assert!(held.compromised);

        // Stale lock can be broken by a new acquire.
        set_dir_mtime(&lock_path, old).expect("backdate mtime again");
        let held2 = try_acquire(&lock_path, &timing)
            .expect("break stale")
            .expect("stale lock broken");
        held2.release();
        assert!(!lock_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
