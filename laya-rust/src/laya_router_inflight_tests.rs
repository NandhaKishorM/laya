//! A build in flight when its name is re-registered or unregistered: ports `_test_replace_during_build`
//! and `_test_queued_replacements` of `tests/test_router.py` (upstream ed8bef7c). Inside the crate so
//! that a test can tell when a caller has started waiting, and can hold it there.

use super::*;
use crate::answers::Usage;
use crate::hooks::{Hook, HookRef};
use std::sync::mpsc;
use std::time::Duration;

const LIMIT: Duration = Duration::from_secs(10);

/// Lets a test see the callers of [`InFlight::wait`] arrive, and hold them after the build has
/// finished: Python patches `done.wait` for both.
#[derive(Default)]
pub(super) struct Seam {
    /// (callers that have called `wait`, whether they are held)
    state: Mutex<(usize, bool)>,
    changed: Condvar,
}

impl Seam {
    pub(super) fn arrive(&self) {
        self.state.lock().unwrap().0 += 1;
        self.changed.notify_all();
    }

    pub(super) fn resume(&self) {
        let state = self.state.lock().unwrap();
        let (_state, timeout) = self
            .changed
            .wait_timeout_while(state, LIMIT, |s| s.1)
            .unwrap();
        assert!(!timeout.timed_out(), "a held caller was never released");
    }

    fn await_waiters(&self, count: usize) {
        let state = self.state.lock().unwrap();
        let (_state, timeout) = self
            .changed
            .wait_timeout_while(state, LIMIT, |s| s.0 < count)
            .unwrap();
        assert!(!timeout.timed_out(), "no caller waited for the build");
    }

    fn hold(&self, held: bool) {
        self.state.lock().unwrap().1 = held;
        self.changed.notify_all();
    }
}

/// What a fake predictor was built from: source, revision and expected digests.
type Config = (String, Option<String>, Option<IndexMap<String, String>>);

struct Fake(Config);

impl LayaPredictor for Fake {
    fn predict(&self, _state: Value, questions: &QuestionSet) -> Result<LayaResult> {
        Ok(LayaResult::new(
            format!("{}@{}", self.0.0, self.0.1.as_deref().unwrap_or("-")),
            questions.ids().map(String::from).collect(),
            HashMap::new(),
            Usage::default(),
        ))
    }

    fn revision(&self) -> Option<String> {
        self.0.1.clone()
    }
}

fn config_of(options: &LayaOptions) -> Config {
    (
        options.hugging_face_repo.clone(),
        options.revision.clone(),
        options.expected_sha256.clone(),
    )
}

/// A step of a fake build: announces itself, then blocks until the test releases it.
struct Gate {
    started: mpsc::Receiver<()>,
    release: mpsc::Sender<()>,
}

type GateEnd = (mpsc::Sender<()>, mpsc::Receiver<()>);

fn gate() -> (Gate, GateEnd) {
    let (started_tx, started) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    (Gate { started, release }, (started_tx, release_rx))
}

impl Gate {
    fn await_start(&self) {
        self.started.recv_timeout(LIMIT).expect("the build started");
    }

    fn release(&self) {
        self.release.send(()).expect("the build is waiting");
    }
}

enum Outcome {
    Fail,
    Panic,
    Succeed,
}

/// The sources built, in order.
type Builds = Arc<Mutex<Vec<String>>>;
type Events = Arc<Mutex<Vec<(&'static str, String)>>>;

/// A router whose `n`th build of a source named in `gated` blocks at its gate and then ends as
/// told; every other build succeeds at once.
fn router(
    options: LayaRouterOptions,
    gated: Vec<(&'static str, GateEnd, Outcome)>,
) -> (Arc<LayaRouter>, Builds) {
    let builds: Builds = Arc::default();
    let log = Arc::clone(&builds);
    let gated = Mutex::new(gated);
    let router = LayaRouter::with_named_factory(options, move |_, options| {
        let config = config_of(options);
        log.lock().unwrap().push(config.0.clone());
        let step = {
            let mut gated = gated.lock().unwrap();
            let at = gated.iter().position(|(source, ..)| *source == config.0);
            at.map(|at| gated.remove(at))
        };
        if let Some((source, (started, release), outcome)) = step {
            started.send(()).unwrap();
            release.recv_timeout(LIMIT).expect("released");
            match outcome {
                Outcome::Fail => {
                    return Err(LayaError::Download(format!("{source} failed")));
                }
                Outcome::Panic => panic!("{source} panicked"),
                Outcome::Succeed => {}
            }
        }
        Ok(Arc::new(Fake(config)) as Arc<dyn LayaPredictor>)
    })
    .expect("router builds");
    (Arc::new(router), builds)
}

struct Recorder(Events);

impl Hook for Recorder {
    fn on_load(
        &self,
        ctx: &mut PredictContext,
    ) -> std::result::Result<(), crate::hooks::HookError> {
        let name = ctx.model.clone().unwrap_or_default();
        self.0.lock().unwrap().push(("load", name));
        Ok(())
    }

    fn on_evict(
        &self,
        ctx: &mut PredictContext,
    ) -> std::result::Result<(), crate::hooks::HookError> {
        let name = ctx.model.clone().unwrap_or_default();
        self.0.lock().unwrap().push(("evict", name));
        Ok(())
    }
}

fn options(revision: Option<&str>, events: &Events) -> LayaRouterOptions {
    let hook: HookRef = Arc::new(Recorder(Arc::clone(events)));
    LayaRouterOptions {
        models: IndexMap::from([("tone".to_string(), CheckpointSource::repo("acme/v1"))]),
        revisions: revision
            .map(|r| IndexMap::from([("tone".to_string(), Some(r.to_string()))]))
            .unwrap_or_default(),
        hooks: HookSettings {
            hooks: vec![hook],
            ..Default::default()
        },
        ..LayaRouterOptions::default()
    }
}

/// Runs `call` on its own thread; the receiver yields its result.
fn spawn<T: Send + 'static>(
    router: &Arc<LayaRouter>,
    call: impl FnOnce(&LayaRouter) -> T + Send + 'static,
) -> mpsc::Receiver<T> {
    let (done, result) = mpsc::channel();
    let router = Arc::clone(router);
    std::thread::spawn(move || {
        let _ = done.send(call(&router));
    });
    result
}

fn finished<T>(result: &mpsc::Receiver<T>) -> T {
    result.recv_timeout(LIMIT).expect("the call finished")
}

/// The newest build of `tone` in flight.
fn pending(router: &LayaRouter) -> Arc<InFlight> {
    Arc::clone(&router.lock_state().loading["tone"])
}

fn load(router: &LayaRouter) -> Result<Arc<dyn LayaPredictor>> {
    router.load("tone")
}

fn error_of<T>(result: Result<T>) -> String {
    result.err().expect("an error").to_string()
}

/// A finished build and a delayed cleanup both belong to the old registration.
fn replace_during_build(source: &'static str, attach: bool, unregister: bool) {
    let events: Events = Arc::default();
    let (old, end) = gate();
    let (router, _) = router(
        options(Some("old"), &events),
        vec![("acme/v1", end, Outcome::Succeed)],
    );
    let first = spawn(&router, load);
    old.await_start();
    let build = pending(&router);
    // Let the build finish before the thread waiting for it gets to run again.
    build.seam.hold(true);
    let change = spawn(&router, move |r| {
        if unregister {
            r.unregister("tone")
        } else {
            r.register("tone", CheckpointSource::repo(source), Some("new"))
                .map(drop)
        }
    });
    build.seam.await_waiters(1);
    if unregister {
        router
            .register("tone", CheckpointSource::repo(source), Some("new"))
            .unwrap();
    }
    router
        .lock_state()
        .revisions
        .insert("tone".to_string(), Some("new".to_string()));
    let hot: Option<Arc<dyn LayaPredictor>> = attach.then(|| {
        let config = (source.to_string(), Some("new".to_string()), None);
        router.attach("tone", Arc::new(Fake(config))).unwrap()
    });
    old.release();
    let original = finished(&first).unwrap();
    assert_eq!(Some("old".to_string()), original.revision());
    let result = router
        .predict("hello", &QuestionSet::new(), Some("tone"), None, None)
        .unwrap();
    let current = router.load("tone").unwrap();
    build.seam.hold(false);
    finished(&change).unwrap();

    assert_eq!(format!("{source}@new"), result.model());
    assert_eq!(
        Some("new".to_string()),
        router.registered()["tone"].description
    );
    assert_eq!(
        vec![("tone".to_string(), Some("new".to_string()))],
        router.loaded_revisions_by_name()
    );
    assert_eq!(vec!["tone".to_string()], router.loaded_names());
    let resident = Arc::clone(&router.lock_state().loaded["tone"]);
    assert!(Arc::ptr_eq(&resident, hot.as_ref().unwrap_or(&current)));
    let expected: Vec<(&str, String)> = if attach {
        Vec::new()
    } else {
        vec![("load", "tone".to_string())]
    };
    assert_eq!(expected, *events.lock().unwrap());
}

#[test]
fn unregister_and_register_during_a_build() {
    replace_during_build("acme/v2", false, true);
}

#[test]
fn a_new_revision_of_the_same_source_during_a_build() {
    replace_during_build("acme/v1", false, true);
}

#[test]
fn an_attach_after_a_replacement_during_a_build() {
    replace_during_build("acme/v2", true, true);
}

#[test]
fn register_over_a_name_during_a_build() {
    replace_during_build("acme/v2", false, false);
}

/// Only callers of v1 inherit its failure. A queued v2 keeps its own source and pins.
#[test]
fn queued_replacements_keep_their_own_source_pins_and_failure() {
    let events: Events = Arc::default();
    let (old, end) = gate();
    let (router, builds) = router(
        options(Some("first"), &events),
        vec![("acme/v1", end, Outcome::Fail)],
    );
    let first = spawn(&router, load);
    old.await_start();
    let v1 = pending(&router);
    let peer = spawn(&router, load);
    v1.seam.await_waiters(1);
    let replace = spawn(&router, |r| {
        r.register("tone", CheckpointSource::repo("acme/v2"), None)
    });
    v1.seam.await_waiters(2);
    let pin = IndexMap::from([("model.onnx".to_string(), "a".repeat(64))]);
    {
        let mut state = router.lock_state();
        state
            .revisions
            .insert("tone".to_string(), Some("second".to_string()));
        state
            .sha256_digests
            .insert("tone".to_string(), Some(pin.clone()));
    }
    let second = spawn(&router, load);
    v1.seam.await_waiters(3);
    let v2 = pending(&router);
    assert!(!Arc::ptr_eq(&v1, &v2), "the queued load is its own build");
    let remove = spawn(&router, |r| r.unregister("tone"));
    v2.seam.await_waiters(1);
    router
        .register("tone", CheckpointSource::repo("acme/v3"), None)
        .unwrap();
    old.release();

    assert_eq!("acme/v1 failed", error_of(finished(&first)));
    assert_eq!("acme/v1 failed", error_of(finished(&peer)));
    finished(&replace).unwrap();
    finished(&remove).unwrap();
    let queued = finished(&second).unwrap();
    assert_eq!(Some("second".to_string()), queued.revision());
    let decided = queued.predict(Value::from("x"), &QuestionSet::new());
    assert_eq!("acme/v2@second", decided.unwrap().model());
    assert!(router.loaded_names().is_empty());
    assert!(events.lock().unwrap().is_empty());
    let latest = router.load("tone").unwrap();
    assert_eq!(None, latest.revision());
    assert_eq!(
        vec!["acme/v1", "acme/v2", "acme/v3"],
        *builds.lock().unwrap()
    );
}

#[test]
fn a_queued_load_keeps_the_digests_it_was_queued_with() {
    let events: Events = Arc::default();
    let (old, end) = gate();
    let pin = IndexMap::from([("model.onnx".to_string(), "a".repeat(64))]);
    let seen: Arc<Mutex<Vec<Config>>> = Arc::default();
    let log = Arc::clone(&seen);
    let end = Mutex::new(Some(end));
    let router = Arc::new(
        LayaRouter::with_named_factory(options(None, &events), move |_, options| {
            let config = config_of(options);
            log.lock().unwrap().push(config.clone());
            if let Some((started, release)) = end.lock().unwrap().take() {
                started.send(()).unwrap();
                release.recv_timeout(LIMIT).expect("released");
            }
            Ok(Arc::new(Fake(config)) as Arc<dyn LayaPredictor>)
        })
        .unwrap(),
    );
    let first = spawn(&router, load);
    old.await_start();
    let v1 = pending(&router);
    let replace = spawn(&router, |r| {
        r.register("tone", CheckpointSource::repo("acme/v2"), None)
    });
    v1.seam.await_waiters(1);
    router
        .lock_state()
        .sha256_digests
        .insert("tone".to_string(), Some(pin.clone()));
    let second = spawn(&router, load);
    v1.seam.await_waiters(2);
    router.lock_state().sha256_digests.remove("tone");
    old.release();

    finished(&first).unwrap();
    finished(&replace).unwrap();
    finished(&second).unwrap();
    assert_eq!(
        ("acme/v2".to_string(), None, Some(pin)),
        seen.lock().unwrap()[1]
    );
}

#[test]
fn joined_callers_share_the_failure_and_the_next_one_builds_again() {
    let events: Events = Arc::default();
    let (old, end) = gate();
    let (router, builds) = router(
        options(None, &events),
        vec![("acme/v1", end, Outcome::Fail)],
    );
    let first = spawn(&router, load);
    old.await_start();
    let build = pending(&router);
    let peer = spawn(&router, load);
    build.seam.await_waiters(1);
    old.release();

    for result in [finished(&first), finished(&peer)] {
        match result {
            Err(LayaError::Download(text)) => assert_eq!("acme/v1 failed", text),
            other => panic!("expected the builder's error, got {:?}", other.err()),
        }
    }
    assert_eq!(1, builds.lock().unwrap().len());
    router.load("tone").unwrap();
    assert_eq!(2, builds.lock().unwrap().len());
}

#[test]
fn a_panicking_build_releases_its_waiters() {
    let events: Events = Arc::default();
    let (old, end) = gate();
    let (router, builds) = router(
        options(None, &events),
        vec![("acme/v1", end, Outcome::Panic)],
    );
    let first = spawn(&router, load);
    old.await_start();
    let build = pending(&router);
    let peer = spawn(&router, load);
    build.seam.await_waiters(1);
    old.release();

    assert_eq!(
        "laya: the build of checkpoint 'tone' panicked",
        error_of(finished(&peer))
    );
    // The builder's thread unwound, so it sent nothing.
    assert!(first.recv_timeout(LIMIT).is_err());
    assert!(router.lock_state().loading.is_empty());
    router.load("tone").unwrap();
    assert_eq!(2, builds.lock().unwrap().len());
}

/// `unload` of the name, or of everything, returns only once the retired build and the one
/// queued behind it have both finished.
fn unload_waits_for_the_chain(name: Option<&'static str>) {
    let events: Events = Arc::default();
    let (old, old_end) = gate();
    let (new, new_end) = gate();
    let (router, _) = router(
        options(None, &events),
        vec![
            ("acme/v1", old_end, Outcome::Succeed),
            ("acme/v2", new_end, Outcome::Succeed),
        ],
    );
    let first = spawn(&router, load);
    old.await_start();
    let v1 = pending(&router);
    let replace = spawn(&router, |r| {
        r.register("tone", CheckpointSource::repo("acme/v2"), None)
    });
    v1.seam.await_waiters(1);
    let second = spawn(&router, load);
    v1.seam.await_waiters(2);
    let v2 = pending(&router);
    let unload = spawn(&router, move |r| r.unload(name));
    v2.seam.await_waiters(1);
    old.release();
    new.await_start();
    assert!(
        unload.try_recv().is_err(),
        "the queued build is still running"
    );
    new.release();

    finished(&unload).unwrap();
    finished(&first).unwrap();
    finished(&replace).unwrap();
    finished(&second).unwrap();
    assert!(router.loaded_names().is_empty());
    let mut seen = events.lock().unwrap().clone();
    // The load hook and the unload run on different threads.
    seen.sort();
    assert_eq!(
        vec![("evict", "tone".to_string()), ("load", "tone".to_string())],
        seen
    );
}

#[test]
fn unload_of_a_name_waits_for_the_whole_chain() {
    unload_waits_for_the_chain(Some("tone"));
}

#[test]
fn unload_of_everything_waits_for_the_whole_chain() {
    unload_waits_for_the_chain(None);
}

#[test]
fn a_predictor_attached_during_a_build_is_kept_and_fires_no_on_load() {
    let events: Events = Arc::default();
    let (old, end) = gate();
    let (router, _) = router(
        options(None, &events),
        vec![("acme/v1", end, Outcome::Succeed)],
    );
    let first = spawn(&router, load);
    old.await_start();
    let hot = router
        .attach("tone", Arc::new(Fake(("hot".to_string(), None, None))))
        .unwrap();
    old.release();
    assert!(Arc::ptr_eq(&hot, &finished(&first).unwrap()));
    assert!(events.lock().unwrap().is_empty());
}
