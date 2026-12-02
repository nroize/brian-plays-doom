//! Cross-platform graceful GPU yield guard (Windows Ctrl+C / Unix SIGINT+SIGTERM,
//! wall-clock `--max-minutes` budget, and `--yield-on-file` sentinel watcher).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum YieldReason {
    InterruptSignal,
    MaxMinutesReached,
    YieldSentinelFile(PathBuf),
}

impl std::fmt::Display for YieldReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InterruptSignal => write!(f, "interrupt signal (Ctrl+C / SIGTERM)"),
            Self::MaxMinutesReached => write!(f, "max wall-clock time budget reached"),
            Self::YieldSentinelFile(p) => write!(f, "yield sentinel file detected: {}", p.display()),
        }
    }
}

pub struct YieldGuard {
    interrupted: Arc<AtomicBool>,
    start: Instant,
    max_duration: Option<Duration>,
    yield_file: Option<PathBuf>,
}

impl YieldGuard {
    pub fn new(max_minutes: Option<f64>, yield_file: Option<PathBuf>) -> Self {
        let interrupted = Arc::new(AtomicBool::new(false));
        let flag = interrupted.clone();
        // Best-effort registration (ignore error if already registered in tests)
        let _ = ctrlc::set_handler(move || {
            flag.store(true, Ordering::SeqCst);
        });
        Self {
            interrupted,
            start: Instant::now(),
            max_duration: max_minutes.map(|m| Duration::from_secs_f64((m * 60.0).max(0.0))),
            yield_file,
        }
    }

    pub fn should_yield(&self) -> Option<YieldReason> {
        if self.interrupted.load(Ordering::SeqCst) {
            return Some(YieldReason::InterruptSignal);
        }
        if let Some(limit) = self.max_duration {
            if self.start.elapsed() >= limit {
                return Some(YieldReason::MaxMinutesReached);
            }
        }
        if let Some(ref path) = self.yield_file {
            if path.exists() {
                return Some(YieldReason::YieldSentinelFile(path.clone()));
            }
        }
        None
    }

    pub fn elapsed_secs(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
}
