//! The unreachable `temperature_by_options` warning for a checkpoint's own table
//! (`warn_unreachable_temperature_buckets(.., "this checkpoint")` in `ONNXAgent.__init__`), with
//! Python's text and order. Records the `log` output of one process, so this file holds a single
//! test.

use laya::lang_temperatures::LangTemperature;
use laya::laya_config::LayaConfig;
use std::sync::Mutex;

static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
struct Capture;
impl log::Log for Capture {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        assert_eq!("laya", record.target());
        assert_eq!(log::Level::Warn, record.level());
        SEEN.lock().unwrap().push(record.args().to_string());
    }
    fn flush(&self) {}
}
static LOGGER: Capture = Capture;

fn take() -> Vec<String> {
    std::mem::take(&mut *SEEN.lock().unwrap())
}

fn warning(keys: &str) -> String {
    format!(
        "laya: this checkpoint has temperature_by_options key(s) no question can ask for: {keys}; \
         these entries never apply. A bucket is '<choice|score|noul>:<2|3-5|6-10|11+>' \
         (see common.temp_bucket)."
    )
}

#[test]
fn a_checkpoint_bucket_no_question_can_reach_is_named_once_and_first() {
    log::set_logger(&LOGGER).unwrap();
    log::set_max_level(log::LevelFilter::Warn);

    LayaConfig::parse(
        r#"{"temperature_by_options": {
            "choice:2": 1.1, "choice:3-5": 1.1, "choice:6-10": 1.1, "choice:11+": 1.1,
            "score:2": 1.1, "score:3-5": 1.1, "score:6-10": 1.1, "score:11+": 1.1,
            "noul:2": 1.1, "noul:3-5": 1.1, "noul:6-10": 1.1, "noul:11+": 1.1}}"#,
    )
    .unwrap();
    assert!(take().is_empty(), "every bucket name is reachable");

    // Python shows the text once per process, wherever the load was called from.
    let misspelled = r#"{"temperature_by_options": {"choise:2": 1.5}}"#;
    LayaConfig::parse(misspelled).unwrap();
    assert_eq!(vec![warning("'choise:2'")], take());
    LayaConfig::parse(misspelled).unwrap();
    assert!(take().is_empty(), "a repeat is dropped");

    // Sorted, and before the clamp warning.
    LayaConfig::parse(r#"{"temperature_by_options": {"z": 9.0, "": 1.0, "choice:2": 1.0}}"#)
        .unwrap();
    let seen = take();
    assert_eq!(2, seen.len(), "{seen:?}");
    assert_eq!(warning("'', 'z'"), seen[0]);
    assert!(
        seen[1].starts_with("laya ONNX: this checkpoint ships temperatures"),
        "{seen:?}"
    );

    // Before the table's own warnings.
    let table = vec![(
        "de".to_string(),
        Some(LangTemperature::new().temperature([1.0, 0.1, 1.0])),
    )];
    LayaConfig::parse_with_lang_temperatures(r#"{"temperature_by_options": {"de": 1.0}}"#, &table)
        .unwrap();
    let seen = take();
    assert_eq!(2, seen.len(), "{seen:?}");
    assert_eq!(warning("'de'"), seen[0]);
    assert!(
        seen[1].starts_with("laya: language override 'de' ships invalid"),
        "{seen:?}"
    );

    // Still shown when the table then fails the load.
    let bad = vec![(
        "fr".to_string(),
        Some(LangTemperature::new().temperature([1.0, 2.0])),
    )];
    assert!(
        LayaConfig::parse_with_lang_temperatures(
            r#"{"temperature_by_options": {"fr": 1.0}}"#,
            &bad
        )
        .is_err()
    );
    assert_eq!(vec![warning("'fr'")], take());
}
