//! The C ABI of `include/trit.h`, for every language with a C FFI.
//! A function that fails returns NULL or -1 and sets the error text of the
//! calling thread, which `trit_last_error` returns. No panic crosses the ABI.

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::{Arc, Mutex, Once, OnceLock, RwLock};
use trit::{
    BiasWeights, Cleaner, Device, LoadOptions, Options, Precision, Task, Trit, Voice, Voicing,
};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_error(message: String) {
    let text = CString::new(message.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(text));
}

fn clear_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = None);
}

fn no_unwind<T>(fallback: T, body: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(fallback)
}

/// Runs `body`, turns an `Err` or a panic into the thread's error, and returns `failed`.
fn guard<T>(failed: T, body: impl FnOnce() -> Result<T, String>) -> T {
    keep_worker_panics();
    clear_error();
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(value)) => value,
        Ok(Err(message)) => {
            set_error(message);
            failed
        }
        Err(panic) => {
            set_error(panic_text(panic.as_ref()));
            failed
        }
    }
}

static WORKER_PANIC: Mutex<Option<String>> = Mutex::new(None);

fn keep_worker_panics() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if std::thread::current()
                .name()
                .is_some_and(|name| name.starts_with("trit-speech-"))
            {
                *WORKER_PANIC.lock().unwrap_or_else(|p| p.into_inner()) = Some(info.to_string());
            }
            before(info);
        }));
    });
}

fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    let message = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str));
    let worker = WORKER_PANIC
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
        .filter(|_| message.is_some_and(|m| m.contains("worker thread panicked")));
    match (message, worker) {
        (Some(m), Some(w)) => format!("internal error in trit (panic): {m}: {w}"),
        (Some(m), None) => format!("internal error in trit (panic): {m}"),
        (None, _) => "internal error in trit (panic)".into(),
    }
}

unsafe fn text_arg<'a>(text: *const c_char, name: &str) -> Result<&'a str, String> {
    if text.is_null() {
        return Err(format!("{name} is NULL"));
    }
    CStr::from_ptr(text)
        .to_str()
        .map_err(|_| format!("{name} is not UTF-8"))
}

unsafe fn opt_text<'a>(text: *const c_char, name: &str) -> Result<Option<&'a str>, String> {
    if text.is_null() {
        Ok(None)
    } else {
        text_arg(text, name).map(Some)
    }
}

unsafe fn handle_arg<'a, T>(ptr: *const T, name: &str, loader: &str) -> Result<&'a T, String> {
    ptr.as_ref()
        .ok_or_else(|| format!("{name} is NULL; call {loader} first"))
}

unsafe fn free_ptr<T>(ptr: *mut T) {
    no_unwind((), || {
        if !ptr.is_null() {
            drop(Box::from_raw(ptr));
        }
    });
}

unsafe fn samples_arg<'a>(samples: *const f32, count: usize) -> Result<&'a [f32], String> {
    if count == 0 {
        return Ok(&[]);
    }
    if samples.is_null() {
        return Err("samples is NULL".into());
    }
    if !samples.is_aligned() {
        return Err("samples pointer is not 4-byte aligned".into());
    }
    if count > (isize::MAX as usize) / std::mem::size_of::<f32>() {
        return Err(format!("samples count {count} is too large"));
    }
    Ok(std::slice::from_raw_parts(samples, count))
}

unsafe fn json_object(
    options: *const c_char,
    example: &str,
) -> Result<Option<serde_json::Map<String, serde_json::Value>>, String> {
    let Some(text) = opt_text(options, "options")? else {
        return Ok(None);
    };
    let text = text.trim();
    if text.is_empty() {
        return Ok(None);
    }
    match serde_json::from_str::<serde_json::Value>(text)
        .map_err(|e| format!("options is not JSON: {e}"))?
    {
        serde_json::Value::Object(object) => Ok(Some(object)),
        _ => Err(format!("options is not a JSON object; example: {example}")),
    }
}

fn static_text(text: &'static str) -> *const c_char {
    static TEXTS: RwLock<Vec<(&'static str, CString)>> = RwLock::new(Vec::new());
    if let Some((_, known)) = TEXTS
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .find(|(k, _)| *k == text)
    {
        return known.as_ptr();
    }
    let mut texts = TEXTS.write().unwrap_or_else(|p| p.into_inner());
    if let Some((_, known)) = texts.iter().find(|(k, _)| *k == text) {
        return known.as_ptr();
    }
    let owned = CString::new(text).unwrap_or_default();
    let ptr = owned.as_ptr();
    texts.push((text, owned));
    ptr
}

fn owned_text(text: String) -> *mut c_char {
    CString::new(text.replace('\0', " "))
        .unwrap_or_default()
        .into_raw()
}

fn clamped_int(n: usize) -> c_int {
    n.min(c_int::MAX as usize) as c_int
}

#[no_mangle]
pub extern "C" fn trit_version() -> *const c_char {
    no_unwind(c"".as_ptr(), || {
        static VERSION: OnceLock<CString> = OnceLock::new();
        VERSION
            .get_or_init(|| CString::new(trit::VERSION).unwrap_or_default())
            .as_ptr()
    })
}

#[no_mangle]
pub extern "C" fn trit_last_error() -> *const c_char {
    no_unwind(c"".as_ptr(), || {
        LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
            Some(text) => text.as_ptr(),
            None => c"".as_ptr(),
        })
    })
}

/// # Safety
/// `model_dir` is NULL or a NUL-terminated UTF-8 path.
#[no_mangle]
pub unsafe extern "C" fn trit_load(model_dir: *const c_char) -> *mut Trit {
    trit_load_ex(model_dir, std::ptr::null(), std::ptr::null())
}

/// # Safety
/// `model_dir` and `precision` are NULL or NUL-terminated UTF-8 strings.
#[no_mangle]
pub unsafe extern "C" fn trit_load_with(
    model_dir: *const c_char,
    precision: *const c_char,
) -> *mut Trit {
    trit_load_ex(model_dir, precision, std::ptr::null())
}

/// # Safety
/// `model_dir`, `precision`, and `device` are NULL or NUL-terminated UTF-8 strings.
#[no_mangle]
pub unsafe extern "C" fn trit_load_ex(
    model_dir: *const c_char,
    precision: *const c_char,
    device: *const c_char,
) -> *mut Trit {
    guard(std::ptr::null_mut(), || {
        let explicit = opt_text(model_dir, "model_dir")?.map(Path::new);
        load_engine(explicit, &load_options(precision, device)?)
    })
}

fn load_engine(explicit: Option<&Path>, options: &LoadOptions) -> Result<*mut Trit, String> {
    let dir = trit::find_model(explicit).ok_or_else(|| trit::missing_model(explicit))?;
    Ok(Box::into_raw(Box::new(Trit::load_with(&dir, options)?)))
}

const LOAD_KEYS: &str = "precision, device, cache";

/// # Safety
/// `model_dir` and `options` are NULL or NUL-terminated UTF-8 strings.
#[no_mangle]
pub unsafe extern "C" fn trit_load_json(
    model_dir: *const c_char,
    options: *const c_char,
) -> *mut Trit {
    guard(std::ptr::null_mut(), || {
        let explicit = opt_text(model_dir, "model_dir")?.map(Path::new);
        let mut load = LoadOptions::default();
        if let Some(object) = json_object(options, "{\"cache\": true}")? {
            for (key, value) in &object {
                let wrong = || format!("options.{key} cannot be {value}");
                match key.as_str() {
                    "precision" => {
                        load.precision = Precision::parse(value.as_str().ok_or_else(wrong)?)?
                    }
                    "device" => load.device = Device::parse(value.as_str().ok_or_else(wrong)?)?,
                    "cache" => load.cache = value.as_bool().ok_or_else(wrong)?,
                    _ => return Err(format!("unknown option {key}; valid options: {LOAD_KEYS}")),
                }
            }
        }
        load_engine(explicit, &load)
    })
}

pub type TritLogFn = extern "C" fn(message: *const c_char, user_data: *mut c_void);

#[no_mangle]
pub extern "C" fn trit_set_log(callback: Option<TritLogFn>, user_data: *mut c_void) {
    no_unwind((), || {
        let data = user_data as usize;
        trit::set_log(callback.map(|callback| -> Arc<dyn Fn(&str) + Send + Sync> {
            Arc::new(move |message: &str| {
                if let Ok(text) = CString::new(message.replace('\0', " ")) {
                    callback(text.as_ptr(), data as *mut c_void);
                }
            })
        }));
    });
}

static RUNNING: Mutex<Vec<(usize, trit::Cancel)>> = Mutex::new(Vec::new());

struct Running(usize, trit::Cancel);

impl Running {
    fn start(engine: &Trit, options: &mut Options) -> Self {
        let cancel = trit::Cancel::new();
        options.cancel = Some(cancel.clone());
        let key = std::ptr::from_ref(engine) as usize;
        RUNNING
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((key, cancel.clone()));
        Self(key, cancel)
    }

    fn finish<T>(self, value: T) -> Result<T, String> {
        if self.1.is_cancelled() {
            Err("the call was cancelled (trit_cancel)".into())
        } else {
            Ok(value)
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let mut running = RUNNING.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(at) = running
            .iter()
            .position(|(key, cancel)| *key == self.0 && *cancel == self.1)
        {
            running.swap_remove(at);
        }
    }
}

/// # Safety
/// `engine` is NULL or a pointer from `trit_load` that was not freed.
#[no_mangle]
pub unsafe extern "C" fn trit_cancel(engine: *const Trit) -> c_int {
    guard(-1, || {
        let key = std::ptr::from_ref(handle_arg(engine, "engine", "trit_load")?) as usize;
        let running = RUNNING.lock().unwrap_or_else(|p| p.into_inner());
        let count = running
            .iter()
            .filter(|(owner, _)| *owner == key)
            .map(|(_, cancel)| cancel.cancel())
            .count();
        Ok(clamped_int(count))
    })
}

#[no_mangle]
pub extern "C" fn trit_gpu_info() -> *mut c_char {
    guard(std::ptr::null_mut(), || trit::gpu_adapter().map(owned_text))
}

unsafe fn load_options(
    precision: *const c_char,
    device: *const c_char,
) -> Result<LoadOptions, String> {
    let mut options = LoadOptions::default();
    if let Some(p) = opt_text(precision, "precision")? {
        options.precision = Precision::parse(p)?;
    }
    if let Some(d) = opt_text(device, "device")? {
        options.device = Device::parse(d)?;
    }
    Ok(options)
}

#[no_mangle]
pub extern "C" fn trit_release_memory() {
    no_unwind((), trit::release_memory);
}

/// # Safety
/// `engine` is NULL or a pointer from `trit_load` that was not freed.
#[no_mangle]
pub unsafe extern "C" fn trit_prefetch_weights(engine: *const Trit) -> c_int {
    guard(-1, || {
        handle_arg(engine, "engine", "trit_load")?.prefetch_weights();
        Ok(0)
    })
}

/// # Safety
/// `engine` is NULL or a pointer from `trit_load` that was not freed.
#[no_mangle]
pub unsafe extern "C" fn trit_loaded_from_cache(engine: *const Trit) -> c_int {
    guard(-1, || {
        Ok(c_int::from(
            handle_arg(engine, "engine", "trit_load")?.loaded_from_cache(),
        ))
    })
}

/// # Safety
/// `engine` is NULL or a pointer from `trit_load` that was not freed.
#[no_mangle]
pub unsafe extern "C" fn trit_free(engine: *mut Trit) {
    free_ptr(engine);
}

/// # Safety
/// `engine` is NULL or a pointer from `trit_load` that was not freed.
#[no_mangle]
pub unsafe extern "C" fn trit_kind(engine: *const Trit) -> *const c_char {
    no_unwind(std::ptr::null(), || {
        engine
            .as_ref()
            .map_or(std::ptr::null(), |e| static_text(e.kind()))
    })
}

unsafe fn lang_options(language: *const c_char, beam: c_int) -> Result<Options, String> {
    let mut options = Options {
        language: opt_text(language, "language")?.and_then(trit::language_code),
        ..Options::default()
    };
    options.beam = usize::try_from(beam).map_err(|_| format!("beam {beam} is below 0"))?;
    Ok(options)
}

fn run_text(engine: &Trit, samples: &[f32], mut options: Options) -> Result<*mut c_char, String> {
    let running = Running::start(engine, &mut options);
    let text = engine.transcribe_with(samples, &options);
    Ok(owned_text(running.finish(text)?))
}

fn run_json(
    engine: &Trit,
    samples: &[f32],
    mut options: Options,
    timestamps: bool,
) -> Result<*mut c_char, String> {
    let running = Running::start(engine, &mut options);
    let (text, segments) = engine.transcript(samples, &options, timestamps);
    let json = serde_json::json!({
        "text": text,
        "segments": segments.iter().map(trit::Segment::json).collect::<Vec<_>>(),
    })
    .to_string();
    Ok(owned_text(running.finish(json)?))
}

/// # Safety
/// `engine` is from `trit_load`; `samples` points to `count` floats; `language` is NULL or UTF-8.
#[no_mangle]
pub unsafe extern "C" fn trit_transcribe(
    engine: *const Trit,
    samples: *const f32,
    count: usize,
    language: *const c_char,
) -> *mut c_char {
    trit_transcribe_with(engine, samples, count, language, 0)
}

/// # Safety
/// As for `trit_transcribe`.
#[no_mangle]
pub unsafe extern "C" fn trit_transcribe_with(
    engine: *const Trit,
    samples: *const f32,
    count: usize,
    language: *const c_char,
    beam: c_int,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let engine = handle_arg(engine, "engine", "trit_load")?;
        let options = lang_options(language, beam)?;
        engine.check(&options)?;
        let samples = samples_arg(samples, count)?;
        run_text(engine, samples, options)
    })
}

/// # Safety
/// `engine` is from `trit_load`; `path` is UTF-8; `language` is NULL or UTF-8.
#[no_mangle]
pub unsafe extern "C" fn trit_transcribe_wav(
    engine: *const Trit,
    path: *const c_char,
    language: *const c_char,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let engine = handle_arg(engine, "engine", "trit_load")?;
        let options = lang_options(language, 0)?;
        engine.check(&options)?;
        let samples = trit::read_wav(Path::new(text_arg(path, "path")?))?;
        run_text(engine, &samples, options)
    })
}

const OPTION_KEYS: &str = "language, task, beam, fallback, timestamps, sample_rate";

struct Request {
    options: Options,
    timestamps: bool,
    sample_rate: Option<u32>,
}

impl Request {
    fn at_16_khz<'a>(&self, samples: &'a [f32]) -> Result<std::borrow::Cow<'a, [f32]>, String> {
        match self.sample_rate {
            Some(rate) if rate != trit::SAMPLE_RATE => Ok(trit::resample(samples, rate)?.into()),
            _ => Ok(samples.into()),
        }
    }
}

unsafe fn json_options(options: *const c_char) -> Result<Request, String> {
    let mut parsed = Options::default();
    let mut timestamps = false;
    let mut sample_rate = None;
    if let Some(object) = json_object(options, "{\"language\": \"en\"}")? {
        for (key, value) in &object {
            let wrong = || format!("options.{key} cannot be {value}");
            match key.as_str() {
                "language" => {
                    parsed.language = match value {
                        serde_json::Value::Null => None,
                        serde_json::Value::String(code) => trit::language_code(code),
                        _ => return Err(wrong()),
                    }
                }
                "task" => {
                    parsed.task = value.as_str().and_then(Task::parse).ok_or_else(|| {
                        format!("{}; valid tasks: {}", wrong(), Task::NAMES.join(", "))
                    })?
                }
                "beam" => {
                    parsed.beam = value
                        .as_u64()
                        .and_then(|b| usize::try_from(b).ok())
                        .ok_or_else(wrong)?
                }
                "fallback" => parsed.fallback = Some(value.as_bool().ok_or_else(wrong)?),
                "timestamps" => timestamps = value.as_bool().ok_or_else(wrong)?,
                "sample_rate" => {
                    let rate = value
                        .as_u64()
                        .and_then(|r| u32::try_from(r).ok())
                        .filter(|&r| r > 0);
                    sample_rate = Some(rate.ok_or_else(wrong)?);
                }
                _ => {
                    return Err(format!(
                        "unknown option {key}; valid options: {OPTION_KEYS}"
                    ))
                }
            }
        }
    }
    Ok(Request {
        options: parsed,
        timestamps,
        sample_rate,
    })
}

/// # Safety
/// As for `trit_transcribe`; `options` is NULL or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn trit_transcribe_json(
    engine: *const Trit,
    samples: *const f32,
    count: usize,
    options: *const c_char,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let engine = handle_arg(engine, "engine", "trit_load")?;
        let request = json_options(options)?;
        engine.check(&request.options)?;
        let samples = request.at_16_khz(samples_arg(samples, count)?)?;
        run_json(engine, &samples, request.options, request.timestamps)
    })
}

/// # Safety
/// `engine` is from `trit_load`; `path` is UTF-8; `options` is NULL or UTF-8.
#[no_mangle]
pub unsafe extern "C" fn trit_transcribe_wav_json(
    engine: *const Trit,
    path: *const c_char,
    options: *const c_char,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let engine = handle_arg(engine, "engine", "trit_load")?;
        let request = json_options(options)?;
        if request.sample_rate.is_some() {
            return Err("options.sample_rate is for samples; a WAV file has its own rate".into());
        }
        engine.check(&request.options)?;
        let samples = trit::read_wav(Path::new(text_arg(path, "path")?))?;
        run_json(engine, &samples, request.options, request.timestamps)
    })
}

/// # Safety
/// `text` is NULL or a pointer from a trit function that returns owned text.
#[no_mangle]
pub unsafe extern "C" fn trit_free_text(text: *mut c_char) {
    no_unwind((), || {
        if !text.is_null() {
            drop(CString::from_raw(text));
        }
    });
}

/// # Safety
/// `engine` is from `trit_load`; `terms` is a NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn trit_set_dictionary(engine: *const Trit, terms: *const c_char) -> c_int {
    guard(-1, || {
        let engine = handle_arg(engine, "engine", "trit_load")?;
        let terms: Vec<String> = text_arg(terms, "terms")?
            .lines()
            .map(str::to_string)
            .collect();
        Ok(clamped_int(
            engine.set_dictionary(&terms, BiasWeights::default()).len(),
        ))
    })
}

/// # Safety
/// `model_dir` is NULL or a NUL-terminated UTF-8 path.
#[no_mangle]
pub unsafe extern "C" fn trit_cleaner_load(model_dir: *const c_char) -> *mut Cleaner {
    trit_cleaner_load_ex(model_dir, std::ptr::null(), std::ptr::null())
}

/// # Safety
/// `model_dir` and `precision` are NULL or NUL-terminated UTF-8 strings.
#[no_mangle]
pub unsafe extern "C" fn trit_cleaner_load_with(
    model_dir: *const c_char,
    precision: *const c_char,
) -> *mut Cleaner {
    trit_cleaner_load_ex(model_dir, precision, std::ptr::null())
}

/// # Safety
/// `model_dir`, `precision`, and `device` are NULL or NUL-terminated UTF-8 strings.
#[no_mangle]
pub unsafe extern "C" fn trit_cleaner_load_ex(
    model_dir: *const c_char,
    precision: *const c_char,
    device: *const c_char,
) -> *mut Cleaner {
    guard(std::ptr::null_mut(), || {
        let options = load_options(precision, device)?;
        let explicit = opt_text(model_dir, "model_dir")?.map(Path::new);
        let dir = trit::find_cleanup_model(explicit)
            .ok_or_else(|| trit::missing_cleanup_model(explicit))?;
        Ok(Box::into_raw(Box::new(Cleaner::load_with(&dir, &options)?)))
    })
}

/// # Safety
/// `cleaner` is NULL or a pointer from `trit_cleaner_load` that was not freed.
#[no_mangle]
pub unsafe extern "C" fn trit_cleaner_free(cleaner: *mut Cleaner) {
    free_ptr(cleaner);
}

/// # Safety
/// `cleaner` is from `trit_cleaner_load`; strings are NULL (except `text`) or UTF-8.
#[no_mangle]
pub unsafe extern "C" fn trit_clean(
    cleaner: *const Cleaner,
    text: *const c_char,
    styling: *const c_char,
    structure: *const c_char,
    context: *const c_char,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let cleaner = handle_arg(cleaner, "cleaner", "trit_cleaner_load")?;
        let text = text_arg(text, "text")?;
        let style = trit::Style::named(
            opt_text(styling, "styling")?,
            opt_text(structure, "structure")?,
            opt_text(context, "context")?,
        )
        .map_err(|u| {
            format!(
                "unknown {} `{}`; valid: {}",
                u.setting,
                u.value,
                u.valid.join(", ")
            )
        })?;
        Ok(owned_text(cleaner.clean(text, &style)))
    })
}

/// # Safety
/// `model_dir` is NULL or a NUL-terminated UTF-8 path.
#[no_mangle]
pub unsafe extern "C" fn trit_voice_load(model_dir: *const c_char) -> *mut Voice {
    guard(std::ptr::null_mut(), || {
        let explicit = opt_text(model_dir, "model_dir")?.map(Path::new);
        let dir = trit::find_voice(explicit).ok_or_else(|| trit::missing_voice(explicit))?;
        Ok(Box::into_raw(Box::new(Voice::load(&dir)?)))
    })
}

/// # Safety
/// `voice` is NULL or a pointer from `trit_voice_load` that was not freed.
#[no_mangle]
pub unsafe extern "C" fn trit_voice_free(voice: *mut Voice) {
    free_ptr(voice);
}

/// # Safety
/// `voice` is NULL or a pointer from `trit_voice_load` that was not freed.
#[no_mangle]
pub unsafe extern "C" fn trit_voice_sample_rate(voice: *const Voice) -> c_int {
    guard(-1, || {
        let rate = handle_arg(voice, "voice", "trit_voice_load")?.sample_rate();
        c_int::try_from(rate).map_err(|_| format!("sample rate {rate} overflows c_int"))
    })
}

const VOICE_KEYS: &str = "speed, noise, noise_duration, seed, voice, phonemes";

unsafe fn json_voicing(options: *const c_char) -> Result<Voicing, String> {
    let mut voicing = Voicing::default();
    if let Some(object) = json_object(options, "{\"speed\": 1.1}")? {
        for (key, value) in &object {
            let wrong = || format!("options.{key} cannot be {value}");
            let number = || value.as_f64().map(|v| v as f32).ok_or_else(wrong);
            match key.as_str() {
                "speed" => voicing.speed = Some(number()?),
                "noise" => voicing.noise = Some(number()?),
                "noise_duration" => voicing.noise_duration = Some(number()?),
                "seed" => voicing.seed = value.as_u64().ok_or_else(wrong)?,
                "voice" => {
                    voicing.voice = match value {
                        serde_json::Value::Null => None,
                        serde_json::Value::String(name) => Some(name.clone()),
                        _ => return Err(wrong()),
                    }
                }
                "phonemes" => voicing.phonemes = value.as_bool().ok_or_else(wrong)?,
                _ => return Err(format!("unknown option {key}; valid options: {VOICE_KEYS}")),
            }
        }
    }
    Ok(voicing)
}

/// # Safety
/// `voice` is from `trit_voice_load`; `text` is UTF-8; `options` is NULL or UTF-8; `count` is valid.
#[no_mangle]
pub unsafe extern "C" fn trit_speak(
    voice: *const Voice,
    text: *const c_char,
    options: *const c_char,
    count: *mut usize,
) -> *mut f32 {
    guard(std::ptr::null_mut(), || {
        let voice = handle_arg(voice, "voice", "trit_voice_load")?;
        let count = count.as_mut().ok_or("count is NULL")?;
        *count = 0;
        let samples = voice
            .speak_with(text_arg(text, "text")?, &json_voicing(options)?)?
            .into_boxed_slice();
        *count = samples.len();
        Ok(Box::into_raw(samples).cast::<f32>())
    })
}

/// # Safety
/// `voice` is from `trit_voice_load`; `text` and `path` are UTF-8; `options` is NULL or UTF-8.
#[no_mangle]
pub unsafe extern "C" fn trit_speak_wav(
    voice: *const Voice,
    text: *const c_char,
    path: *const c_char,
    options: *const c_char,
) -> c_int {
    guard(-1, || {
        let voice = handle_arg(voice, "voice", "trit_voice_load")?;
        let samples = voice.speak_with(text_arg(text, "text")?, &json_voicing(options)?)?;
        trit::write_wav(
            Path::new(text_arg(path, "path")?),
            &samples,
            voice.sample_rate(),
        )?;
        Ok(0)
    })
}

pub type TritSamplesFn =
    extern "C" fn(samples: *const f32, count: usize, user_data: *mut c_void) -> c_int;

/// # Safety
/// As for `trit_speak`; `callback` is valid; `user_data` is passed as-is.
#[no_mangle]
pub unsafe extern "C" fn trit_speak_stream(
    voice: *const Voice,
    text: *const c_char,
    options: *const c_char,
    callback: Option<TritSamplesFn>,
    user_data: *mut c_void,
) -> c_int {
    guard(-1, || {
        let voice = handle_arg(voice, "voice", "trit_voice_load")?;
        let callback = callback.ok_or("callback is NULL")?;
        let text = text_arg(text, "text")?;
        let voicing = json_voicing(options)?;
        voice.speak_stream(text, &voicing, &mut |part| {
            callback(part.as_ptr(), part.len(), user_data) != 0
        })?;
        Ok(0)
    })
}

/// # Safety
/// `voice` is NULL or a pointer from `trit_voice_load` that was not freed.
#[no_mangle]
pub unsafe extern "C" fn trit_voice_list(voice: *const Voice) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        Ok(owned_text(
            handle_arg(voice, "voice", "trit_voice_load")?
                .voices()
                .join("\n"),
        ))
    })
}

/// # Safety
/// `voice` is NULL or a pointer from `trit_voice_load` that was not freed.
#[no_mangle]
pub unsafe extern "C" fn trit_voice_kind(voice: *const Voice) -> *const c_char {
    no_unwind(std::ptr::null(), || {
        voice
            .as_ref()
            .map_or(std::ptr::null(), |v| static_text(v.kind()))
    })
}

/// # Safety
/// `voice` is from `trit_voice_load`; `text` is UTF-8; `options` is NULL or UTF-8.
#[no_mangle]
pub unsafe extern "C" fn trit_phonemes(
    voice: *const Voice,
    text: *const c_char,
    options: *const c_char,
) -> *mut c_char {
    guard(std::ptr::null_mut(), || {
        let voice = handle_arg(voice, "voice", "trit_voice_load")?;
        Ok(owned_text(voice.phonemes(
            text_arg(text, "text")?,
            &json_voicing(options)?,
        )?))
    })
}

/// # Safety
/// `samples` is NULL or a pointer from `trit_speak` with matching `count`.
#[no_mangle]
pub unsafe extern "C" fn trit_free_samples(samples: *mut f32, count: usize) {
    no_unwind((), || {
        if !samples.is_null() {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                samples, count,
            )));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_load_options_use_platform_device() {
        // SAFETY: null pointers are accepted by `load_options` to request defaults.
        let options = unsafe { load_options(std::ptr::null(), std::ptr::null()) }.unwrap();
        assert_eq!(options.device, Device::default());
        assert_eq!(options.precision, Precision::Auto);
        assert!(options.cache);

        let gpu = CString::new("gpu").unwrap();
        // SAFETY: `gpu` is a valid nul-terminated C string alive for the call.
        let gpu_options = unsafe { load_options(std::ptr::null(), gpu.as_ptr()) }.unwrap();
        assert_eq!(gpu_options.device, Device::Gpu);

        let auto = CString::new("auto").unwrap();
        // SAFETY: `auto` is a valid nul-terminated C string alive for the call.
        let auto_options = unsafe { load_options(std::ptr::null(), auto.as_ptr()) }.unwrap();
        assert_eq!(auto_options.device, Device::Auto);
    }

    #[test]
    fn samples_arg_rejects_misaligned_and_overflow() {
        let buf = [0u8; 16];
        // SAFETY: `buf` has 16 bytes, so `.add(1)` stays inside the allocation.
        let unaligned = unsafe { buf.as_ptr().add(1) }.cast::<f32>();
        // SAFETY: `samples_arg` rejects misaligned pointers before dereferencing.
        assert!(unsafe { samples_arg(unaligned, 1) }.is_err());
        let aligned = [0.0f32; 2];
        // SAFETY: `samples_arg` rejects oversized lengths before creating a slice.
        assert!(unsafe { samples_arg(aligned.as_ptr(), usize::MAX) }.is_err());
        // SAFETY: zero-length slice is accepted without dereferencing null.
        assert!(unsafe { samples_arg(std::ptr::null(), 0) }
            .unwrap()
            .is_empty());
    }

    #[test]
    fn json_options_rejects_zero_sample_rate() {
        let opts = CString::new(r#"{"sample_rate": 0}"#).unwrap();
        // SAFETY: `opts` is a valid nul-terminated C string alive for the call.
        assert!(unsafe { json_options(opts.as_ptr()) }.is_err());
    }

    #[test]
    fn guard_clears_last_error_without_leaking() {
        set_error("boom".into());
        // SAFETY: `trit_last_error()` returns a valid nul-terminated string on this thread.
        let first = unsafe { CStr::from_ptr(trit_last_error()) };
        assert_eq!(first.to_str().unwrap(), "boom");
        let ok: c_int = guard(-1, || Ok(42));
        assert_eq!(ok, 42);
        // SAFETY: `trit_last_error()` returns a valid nul-terminated string on this thread.
        let cleared = unsafe { CStr::from_ptr(trit_last_error()) };
        assert_eq!(cleared.to_str().unwrap(), "");
    }
}
