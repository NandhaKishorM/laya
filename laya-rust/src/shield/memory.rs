//! What `laya/shield.py` remembers: its records, and `_Box`, the dictionary that forgets.

use std::collections::HashMap;

use indexmap::IndexMap;

const END: usize = usize::MAX;

struct Node<V> {
    key: String,
    value: V,
    prev: usize,
    next: usize,
}

/// Python's `OrderedDict` as the shield uses it: constant-time lookup, removal and moving to the
/// end, and the oldest entry dropped once it holds more than `limit`.
///
/// An entry is reached by its slot. A dropped entry keeps its slot until [`sweep`](Self::sweep),
/// as a Python object stays alive for the call that still holds it.
pub(super) struct Lru<V> {
    slots: HashMap<String, usize>,
    nodes: Vec<Node<V>>,
    free: Vec<usize>,
    dropped: Vec<usize>,
    head: usize,
    tail: usize,
    limit: usize,
}

impl<V: Default> Lru<V> {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            slots: HashMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            dropped: Vec::new(),
            head: END,
            tail: END,
            limit,
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }

    /// The keys, oldest first.
    pub(super) fn keys(&self) -> Vec<String> {
        let mut keys = Vec::with_capacity(self.slots.len());
        let mut at = self.head;
        while at != END {
            keys.push(self.nodes[at].key.clone());
            at = self.nodes[at].next;
        }
        keys
    }

    /// Look up without counting it as a use.
    pub(super) fn get(&self, key: &str) -> Option<&V> {
        self.slots.get(key).map(|&at| &self.nodes[at].value)
    }

    pub(super) fn at_mut(&mut self, slot: usize) -> &mut V {
        &mut self.nodes[slot].value
    }

    /// `_Box.of`: the entry, made if absent, and now the most recently used.
    pub(super) fn of(&mut self, key: &str) -> usize {
        match self.slots.get(key) {
            Some(&at) => {
                self.unlink(at);
                self.link_last(at);
                at
            }
            None => self.push(key, V::default()),
        }
    }

    /// `d[key] = value`: a new key goes last and may push the first out, a known one keeps its place.
    pub(super) fn set(&mut self, key: &str, value: V) {
        self.put(key, value);
        self.trim();
    }

    /// [`set`](Self::set) without the limit, for a load that applies it once every key is in.
    pub(super) fn put(&mut self, key: &str, value: V) {
        match self.slots.get(key) {
            Some(&at) => self.nodes[at].value = value,
            None => {
                self.insert(key, value);
            }
        }
    }

    /// Drop the oldest entries over the limit.
    pub(super) fn trim(&mut self) {
        while self.slots.len() > self.limit {
            let oldest = self.nodes[self.head].key.clone();
            self.remove(&oldest);
        }
    }

    pub(super) fn remove(&mut self, key: &str) {
        if let Some(at) = self.slots.remove(key) {
            self.unlink(at);
            self.dropped.push(at);
        }
    }

    pub(super) fn clear(&mut self) {
        *self = Self::new(self.limit);
    }

    /// Free what was dropped, once no slot is held any more.
    pub(super) fn sweep(&mut self) {
        for at in self.dropped.drain(..) {
            self.nodes[at].key = String::new();
            self.nodes[at].value = V::default();
            self.free.push(at);
        }
    }

    /// A new key at the end; the oldest goes if that is one too many.
    fn push(&mut self, key: &str, value: V) -> usize {
        let at = self.insert(key, value);
        self.trim();
        at
    }

    fn insert(&mut self, key: &str, value: V) -> usize {
        let node = Node {
            key: key.to_string(),
            value,
            prev: END,
            next: END,
        };
        let at = match self.free.pop() {
            Some(at) => {
                self.nodes[at] = node;
                at
            }
            None => {
                self.nodes.push(node);
                self.nodes.len() - 1
            }
        };
        self.slots.insert(key.to_string(), at);
        self.link_last(at);
        at
    }

    fn unlink(&mut self, at: usize) {
        let (prev, next) = (self.nodes[at].prev, self.nodes[at].next);
        match prev {
            END => self.head = next,
            _ => self.nodes[prev].next = next,
        }
        match next {
            END => self.tail = prev,
            _ => self.nodes[next].prev = prev,
        }
    }

    fn link_last(&mut self, at: usize) {
        self.nodes[at].prev = self.tail;
        self.nodes[at].next = END;
        match self.tail {
            END => self.head = at,
            tail => self.nodes[tail].next = at,
        }
        self.tail = at;
    }
}

/// An address or a device.
#[derive(Default)]
pub(super) struct Source {
    pub(super) fails: Vec<(f64, String)>,
    pub(super) good: Vec<(f64, String)>,
    pub(super) probes: Vec<f64>,
    pub(super) blocked_until: f64,
    pub(super) reported: f64,
}

#[derive(Default)]
pub(super) struct Account {
    pub(super) since: f64,
    /// id -> [first, last, confirmed]
    pub(super) devices: IndexMap<String, [f64; 3]>,
    /// id -> [first paid or added, last paid, largest, confirmed]
    pub(super) payees: IndexMap<String, [f64; 4]>,
    pub(super) amounts: Vec<(f64, f64)>,
    /// Payments to new payees.
    pub(super) fresh: Vec<(f64, f64, String)>,
    pub(super) fails: Vec<f64>,
    /// contact, password, limit, reported, guessed
    pub(super) marks: IndexMap<String, f64>,
    /// Whose records this account opens -> first time.
    pub(super) records: IndexMap<String, f64>,
    /// Records opened in the last day.
    pub(super) reads: IndexMap<String, f64>,
    /// Record numbers that were refused lately.
    pub(super) denied: IndexMap<String, f64>,
    /// Most records opened in one day so far.
    pub(super) busiest: f64,
    /// Start of the current day.
    pub(super) day: f64,
    /// Last time somebody signed in.
    pub(super) login: f64,
}

#[derive(Default)]
pub(super) struct Session {
    pub(super) account: String,
    pub(super) device: String,
    pub(super) net: String,
    pub(super) start: f64,
    pub(super) confirmed: f64,
    /// Second steps passed in this session.
    pub(super) passes: u32,
    pub(super) moved: bool,
    /// Jumps between two places.
    pub(super) hops: Vec<f64>,
    pub(super) blocked: bool,
}

#[derive(Default)]
pub(super) struct Payee {
    /// account -> (first time, was it a risky payment)
    pub(super) payers: IndexMap<String, (f64, bool)>,
    pub(super) reported: f64,
}
