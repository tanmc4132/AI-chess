//! Batched PUCT MCTS with virtual loss: a port of nn_model._run_mcts_multi and its helpers.
//! Python owns the network: `Search::select` hands out the positions that need it,
//! `Search::expand` takes the outputs back. Everything else (cache, priors, backup) is here.
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rand_distr::{Distribution, Gamma};

use crate::eval::evaluate;
use crate::rules::{Board, Mv, Status};
use crate::tactics::tactical_move_prior_score;

pub const NONE: u32 = u32::MAX;

#[derive(Clone)]
pub struct Node {
    pub board: Option<Board>,
    pub parent: u32,
    pub mv: Option<Mv>,
    pub prior: f64,
    pub visits: i64,
    pub value_sum: f64,
    pub draw_sum: f64,
    pub first_child: u32,
    pub n_children: u32,
    pub expanded: bool,
    pub terminal: Option<f64>,
}

impl Node {
    fn new(board: Option<Board>, parent: u32, mv: Option<Mv>, prior: f64) -> Node {
        Node {
            board,
            parent,
            mv,
            prior,
            visits: 0,
            value_sum: 0.0,
            draw_sum: 0.0,
            first_child: 0,
            n_children: 0,
            expanded: false,
            terminal: None,
        }
    }
    pub fn q(&self) -> f64 {
        if self.visits > 0 { self.value_sum / self.visits as f64 } else { 0.0 }
    }
    pub fn d(&self) -> f64 {
        if self.visits > 0 { self.draw_sum / self.visits as f64 } else { 0.0 }
    }
    pub fn children(&self) -> std::ops::Range<u32> {
        self.first_child..self.first_child + self.n_children
    }
}

pub struct Tree {
    pub nodes: Vec<Node>,
}

pub type SharedTree = Arc<Mutex<Tree>>;

impl Tree {
    pub fn new(board: Board) -> Tree {
        Tree { nodes: vec![Node::new(Some(board), NONE, None, 0.0)] }
    }

    /// Materialize boards from the nearest ancestor that has one down to `idx` (lazy children).
    pub fn ensure_board(&mut self, idx: u32) -> &Board {
        let mut chain = Vec::new();
        let mut i = idx;
        while self.nodes[i as usize].board.is_none() {
            chain.push(i);
            i = self.nodes[i as usize].parent;
            assert!(i != NONE, "node without board and parent");
        }
        for &c in chain.iter().rev() {
            let parent = self.nodes[c as usize].parent as usize;
            let mut b = self.nodes[parent].board.clone().expect("parent board");
            b.push(self.nodes[c as usize].mv.expect("child move"));
            self.nodes[c as usize].board = Some(b);
        }
        self.nodes[idx as usize].board.as_ref().expect("board")
    }

    /// Copy the subtree under `idx` into a new tree whose root (index 0) has no parent.
    pub fn copy_subtree(&mut self, idx: u32) -> Tree {
        self.ensure_board(idx);
        let mut out = Tree { nodes: Vec::new() };
        let mut root = self.nodes[idx as usize].clone();
        root.parent = NONE;
        out.nodes.push(root);
        // BFS: children stay contiguous because a node's children are pushed together
        let mut queue = VecDeque::from([(idx, 0u32)]);
        while let Some((old, new)) = queue.pop_front() {
            let range = self.nodes[old as usize].children();
            let first = out.nodes.len() as u32;
            for c in range.clone() {
                let mut n = self.nodes[c as usize].clone();
                n.parent = new;
                out.nodes.push(n);
            }
            out.nodes[new as usize].first_child = first;
            for (k, c) in range.enumerate() {
                queue.push_back((c, first + k as u32));
            }
        }
        out
    }

    /// Most visited child (ties: higher -Q, then first), as _extract_pv / self-play choose.
    pub fn best_child(&self, idx: u32) -> Option<u32> {
        let mut best: Option<(u32, i64, f64)> = None;
        for c in self.nodes[idx as usize].children() {
            let n = &self.nodes[c as usize];
            let key = (n.visits, -n.q());
            if best.map_or(true, |(_, v, q)| key.0 > v || (key.0 == v && key.1 > q)) {
                best = Some((c, key.0, key.1));
            }
        }
        best.map(|b| b.0)
    }

    /// Principal variation in SAN from `idx` (that node's move first), like _extract_pv.
    pub fn pv_san(&mut self, idx: u32, max_plies: usize) -> Vec<String> {
        let mut pv = Vec::new();
        let mut node = idx;
        while pv.len() < max_plies {
            let Some(mv) = self.nodes[node as usize].mv else { break };
            let parent = self.nodes[node as usize].parent;
            let san = match parent {
                NONE => mv.uci(),
                p => match &self.nodes[p as usize].board {
                    Some(b) => b.san(mv, &b.legal_moves()),
                    None => mv.uci(),
                },
            };
            pv.push(san);
            match self.best_child(node) {
                Some(c) => node = c,
                None => break,
            }
        }
        pv
    }
}

pub fn mix_dirichlet(priors: &mut [f64]) {
    if priors.len() <= 1 {
        return;
    }
    let gamma = Gamma::new(0.3, 1.0).expect("gamma");
    let mut rng = rand::rng();
    let noise: Vec<f64> = priors.iter().map(|_| gamma.sample(&mut rng)).collect();
    let s: f64 = noise.iter().sum();
    let s = if s == 0.0 { 1.0 } else { s };
    for (p, n) in priors.iter_mut().zip(noise) {
        *p = 0.75 * *p + 0.25 * (n / s);
    }
}

/// NN evaluation of one position: value = P(win) - P(loss), probabilities per legal move, P(draw).
pub struct CacheEntry {
    pub value: f64,
    pub draw: f64,
    pub probs: Vec<(u16, f64)>,
}

impl CacheEntry {
    fn prob(&self, policy: usize) -> Option<f64> {
        self.probs.iter().find(|(i, _)| *i as usize == policy).map(|(_, p)| *p)
    }
}

/// Bounded FIFO cache keyed by Zobrist hash (oldest insert evicted first, like _cache_put).
pub struct EvalCache {
    pub cap: usize,
    pub map: HashMap<u64, Arc<CacheEntry>>,
    pub order: VecDeque<u64>,
}

impl EvalCache {
    pub fn new(cap: usize) -> EvalCache {
        EvalCache { cap, map: HashMap::new(), order: VecDeque::new() }
    }
    pub fn put(&mut self, key: u64, e: Arc<CacheEntry>) {
        if self.map.contains_key(&key) {
            return;
        }
        if self.map.len() >= self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.map.insert(key, e);
        self.order.push_back(key);
    }
    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }
}

fn terminal_draw(v: f64) -> f64 {
    if v == 0.0 { 1.0 } else { 0.0 }
}

/// A node waiting for its network evaluation.
struct Req {
    root: usize,
    node: u32,
    board: Board,
    legal: Vec<Mv>,
    add_dirichlet: bool,
    entry: Option<Arc<CacheEntry>>,
    bpos: usize,
    /// (round item, leaf index) when this expansion belongs to a search round
    slot: Option<(usize, usize)>,
}

struct RoundItem {
    root: usize,
    paths: Vec<Vec<u32>>,
    vals: Vec<(f64, f64)>,
}

struct Pending {
    reqs: Vec<Req>,
    miss_keys: Vec<u64>,
    round: Option<Vec<RoundItem>>,
}

pub struct RootState {
    pub tree: SharedTree,
    pub flag: bool,
    pub prior_visits: i64,
    pub nodes: i64,
    pub depth: i64,
    pub sims: i64,
    pub stalled: bool,
}

#[derive(PartialEq)]
enum Phase {
    Priming,
    Running,
    Done,
}

pub struct Search {
    pub roots: Vec<RootState>,
    simulations: i64,
    batch: usize,
    c_puct: f64,
    w_nn: f64,
    time_limit: Duration,
    deadline: Option<Instant>,
    cache: Arc<Mutex<EvalCache>>,
    phase: Phase,
    pending: Option<Pending>,
}

impl Search {
    /// `roots`: one tree per board, its root at index 0. Reused roots must already be copied in.
    pub fn new(
        roots: Vec<(SharedTree, bool)>,
        simulations: i64,
        batch: usize,
        c_puct: f64,
        time_limit_ms: f64,
        w_nn: f64,
        cache: Arc<Mutex<EvalCache>>,
    ) -> Search {
        let roots = roots
            .into_iter()
            .map(|(tree, flag)| {
                {
                    let mut t = tree.lock().unwrap();
                    let r = &t.nodes[0];
                    if flag && r.expanded && r.n_children > 0 {
                        let range = r.children();
                        let mut pri: Vec<f64> = range.clone().map(|c| t.nodes[c as usize].prior).collect();
                        mix_dirichlet(&mut pri);
                        for (c, p) in range.zip(pri) {
                            t.nodes[c as usize].prior = p;
                        }
                    }
                }
                RootState { tree, flag, prior_visits: 0, nodes: 1, depth: 0, sims: 0, stalled: false }
            })
            .collect();
        Search {
            roots,
            simulations,
            batch: batch.max(1),
            c_puct,
            w_nn,
            time_limit: Duration::from_secs_f64((time_limit_ms / 1000.0).max(0.05)),
            deadline: None,
            cache,
            phase: Phase::Priming,
            pending: None,
        }
    }

    /// Next batch of positions for the network (unique, in request order), or None when finished.
    pub fn select(&mut self) -> Option<Vec<Board>> {
        if self.pending.is_some() {
            panic!("select() called twice without expand()");
        }
        loop {
            match self.phase {
                Phase::Done => return None,
                Phase::Priming => {
                    let mut reqs = Vec::new();
                    for ri in 0..self.roots.len() {
                        let tree = self.roots[ri].tree.clone();
                        let mut t = tree.lock().unwrap();
                        if !t.nodes[0].expanded && t.nodes[0].terminal.is_none() {
                            let flag = self.roots[ri].flag;
                            self.prepare(&mut t, ri, 0, flag, None, &mut reqs);
                        }
                    }
                    if let Some(boards) = self.resolve(reqs, None) {
                        return Some(boards);
                    }
                }
                Phase::Running => {
                    if let Some(boards) = self.start_round() {
                        return Some(boards);
                    }
                }
            }
        }
    }

    /// Network outputs for the boards of the last select(): logits (N*4096), wdl (N*3), win/draw/loss.
    pub fn expand(&mut self, logits: &[f32], wdl: &[f32]) {
        let p = self.pending.take().expect("expand() without select()");
        let n = p.miss_keys.len();
        assert!(logits.len() == n * 4096 && wdl.len() == n * 3, "network output shape");
        let mut entries: Vec<Option<Arc<CacheEntry>>> = vec![None; n];
        let mut reqs = p.reqs;
        {
            let mut cache = self.cache.lock().unwrap();
            for r in reqs.iter_mut().filter(|r| r.entry.is_none()) {
                let b = r.bpos;
                if entries[b].is_none() {
                    let row = &logits[b * 4096..(b + 1) * 4096];
                    let idx: Vec<usize> = r.legal.iter().map(|m| m.policy_index()).collect();
                    let mx = idx.iter().map(|&i| row[i]).fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = idx.iter().map(|&i| (row[i] - mx).exp()).collect();
                    let sum: f32 = ex.iter().sum();
                    let probs = idx.iter().zip(&ex).map(|(&i, &e)| (i as u16, (e / sum) as f64)).collect();
                    let (w, d, l) = (wdl[b * 3] as f64, wdl[b * 3 + 1] as f64, wdl[b * 3 + 2] as f64);
                    let e = match cache.map.get(&p.miss_keys[b]) {
                        Some(e) => e.clone(), // filled meanwhile, as _evaluate_nn_batch re-checks
                        None => Arc::new(CacheEntry { value: w - l, draw: d, probs }),
                    };
                    cache.put(p.miss_keys[b], e.clone());
                    entries[b] = Some(e);
                }
                r.entry = entries[b].clone();
            }
        }
        self.finish(reqs, p.round);
    }

    fn deadline_passed(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }

    /// Expand-or-terminal for one node (the status part of _expand_nodes_batch). Returns the
    /// leaf value when it is terminal; otherwise queues a Req and returns None.
    fn prepare(&self, t: &mut Tree, root: usize, node: u32, add_dirichlet: bool, slot: Option<(usize, usize)>, reqs: &mut Vec<Req>) -> Option<(f64, f64)> {
        if let Some(v) = t.nodes[node as usize].terminal {
            return Some((v, terminal_draw(v)));
        }
        let board = t.ensure_board(node).clone();
        let legal = board.legal_moves();
        let n = &mut t.nodes[node as usize];
        match board.status(&legal) {
            Status::Checkmate => {
                n.expanded = true;
                n.terminal = Some(-1.0);
                Some((-1.0, 0.0))
            }
            Status::Stalemate | Status::FiftyMove | Status::Insufficient => {
                n.expanded = true;
                n.terminal = Some(0.0);
                Some((0.0, 1.0))
            }
            Status::Ongoing => {
                reqs.push(Req { root, node, board, legal, add_dirichlet, entry: None, bpos: 0, slot });
                None
            }
        }
    }

    /// Serve cache hits; if any position still needs the network, park everything and return the
    /// boards. Otherwise finish the step right away and return None.
    fn resolve(&mut self, mut reqs: Vec<Req>, round: Option<Vec<RoundItem>>) -> Option<Vec<Board>> {
        let mut miss_boards = Vec::new();
        let mut miss_keys: Vec<u64> = Vec::new();
        {
            let cache = self.cache.lock().unwrap();
            let mut seen: HashMap<u64, usize> = HashMap::new();
            for r in reqs.iter_mut() {
                let key = r.board.zobrist();
                if let Some(e) = cache.map.get(&key) {
                    r.entry = Some(e.clone());
                } else if let Some(&b) = seen.get(&key) {
                    r.bpos = b;
                } else {
                    r.bpos = miss_boards.len();
                    seen.insert(key, r.bpos);
                    miss_boards.push(r.board.clone());
                    miss_keys.push(key);
                }
            }
        }
        if miss_boards.is_empty() {
            self.finish(reqs, round);
            return None;
        }
        self.pending = Some(Pending { reqs, miss_keys, round });
        Some(miss_boards)
    }

    /// Create children with blended priors for every request, then back up the round (or end priming).
    fn finish(&mut self, reqs: Vec<Req>, round: Option<Vec<RoundItem>>) {
        let w_nn = self.w_nn;
        let w_tac = 1.0 - w_nn;
        let mut round = round;
        for r in reqs {
            let e = r.entry.expect("evaluated");
            let tree = self.roots[r.root].tree.clone();
            let mut t = tree.lock().unwrap();
            let cp_white = evaluate(&r.board) as f64;
            let cp_stm = if r.board.white_to_move { cp_white } else { -cp_white };
            let blended = w_nn * e.value + w_tac * (cp_stm / 450.0).tanh();
            let tac: Vec<f64> = r.legal.iter().map(|&m| tactical_move_prior_score(&r.board, m)).collect();
            let tac_sum: f64 = tac.iter().sum();
            let tac_sum = if tac_sum == 0.0 { 1.0 } else { tac_sum };
            let inv_n = 1.0 / r.legal.len() as f64;
            let mut priors: Vec<f64> = r
                .legal
                .iter()
                .zip(&tac)
                .map(|(m, ts)| w_nn * e.prob(m.policy_index()).unwrap_or(inv_n) + w_tac * (ts / tac_sum))
                .collect();
            if r.add_dirichlet {
                mix_dirichlet(&mut priors);
            }
            let first = t.nodes.len() as u32;
            for (m, p) in r.legal.iter().zip(priors) {
                t.nodes.push(Node::new(None, r.node, Some(*m), p));
            }
            let n = &mut t.nodes[r.node as usize];
            n.first_child = first;
            n.n_children = r.legal.len() as u32;
            n.expanded = true;
            if let (Some((k, i)), Some(items)) = (r.slot, round.as_mut()) {
                items[k].vals[i] = (blended, w_nn * e.draw);
            }
        }
        match round {
            None => {
                // priming done: _run_mcts_multi's stats and deadline start here
                for rs in self.roots.iter_mut() {
                    let t = rs.tree.lock().unwrap();
                    rs.nodes = 1;
                    rs.depth = if t.nodes[0].n_children == 0 { 0 } else { 1 };
                    rs.prior_visits = t.nodes[0].visits;
                }
                self.deadline = Some(Instant::now() + self.time_limit);
                self.phase = Phase::Running;
            }
            Some(items) => {
                for it in items {
                    let tree = self.roots[it.root].tree.clone();
                    let mut t = tree.lock().unwrap();
                    backprop(&mut t, &it.paths, &it.vals);
                    self.roots[it.root].sims += it.paths.len() as i64;
                }
            }
        }
    }

    /// One round of _run_mcts_multi: select leaves in every active tree, expand them.
    fn start_round(&mut self) -> Option<Vec<Board>> {
        let active: Vec<usize> = (0..self.roots.len())
            .filter(|&i| {
                let rs = &self.roots[i];
                let has_children = rs.tree.lock().unwrap().nodes[0].n_children > 0;
                has_children && rs.prior_visits + rs.sims < self.simulations && !rs.stalled
            })
            .collect();
        if active.is_empty() || (active.iter().any(|&i| self.roots[i].sims > 0) && self.deadline_passed()) {
            self.phase = Phase::Done;
            return None;
        }
        let mut items = Vec::new();
        let mut reqs = Vec::new();
        for ri in active {
            let tree = self.roots[ri].tree.clone();
            let mut t = tree.lock().unwrap();
            let remaining = self.simulations - self.roots[ri].prior_visits - self.roots[ri].sims;
            let (paths, leaves) = select_leaves(&mut t, (self.batch as i64).min(remaining) as usize, self.c_puct);
            if paths.is_empty() {
                self.roots[ri].stalled = true;
                continue;
            }
            for p in &paths {
                self.roots[ri].depth = self.roots[ri].depth.max(p.len() as i64 - 1);
            }
            let k = items.len();
            let mut vals = vec![(0.0, 0.0); leaves.len()];
            for (i, &leaf) in leaves.iter().enumerate() {
                let n = &t.nodes[leaf as usize];
                if let Some(v) = n.terminal {
                    vals[i] = (v, terminal_draw(v));
                } else if !n.expanded {
                    self.roots[ri].nodes += 1;
                    if let Some(v) = self.prepare(&mut t, ri, leaf, false, Some((k, i)), &mut reqs) {
                        vals[i] = v;
                    }
                }
            }
            items.push(RoundItem { root: ri, paths, vals });
        }
        self.resolve(reqs, Some(items))
    }
}

/// PUCT selection of up to `target` leaves with virtual loss (_select_leaves).
fn select_leaves(t: &mut Tree, target: usize, c_puct: f64) -> (Vec<Vec<u32>>, Vec<u32>) {
    let mut paths = Vec::new();
    let mut leaves = Vec::new();
    let mut pending: HashSet<u32> = HashSet::new();
    for _ in 0..target {
        let mut node = 0u32;
        let mut path = vec![0u32];
        loop {
            let n = &t.nodes[node as usize];
            if !(n.expanded && n.n_children > 0) {
                break;
            }
            let sqrt_parent = ((n.visits + 1) as f64).sqrt();
            let mut best_score = -1e9;
            let mut best = n.first_child;
            for c in n.children() {
                let ch = &t.nodes[c as usize];
                let sc = -ch.q() + c_puct * ch.prior * (sqrt_parent / (1 + ch.visits) as f64);
                if sc > best_score {
                    best_score = sc;
                    best = c;
                }
            }
            node = best;
            path.push(node);
        }
        let leaf = &t.nodes[node as usize];
        let open = !leaf.expanded && leaf.terminal.is_none();
        if open && pending.contains(&node) {
            break;
        }
        t.nodes[0].visits += 1;
        for &i in &path[1..] {
            let n = &mut t.nodes[i as usize];
            n.visits += 1;
            n.value_sum += 1.0;
        }
        paths.push(path);
        leaves.push(node);
        if open {
            pending.insert(node);
        }
    }
    (paths, leaves)
}

/// Revert virtual loss, then back up (value flips sign per ply, draw does not).
fn backprop(t: &mut Tree, paths: &[Vec<u32>], vals: &[(f64, f64)]) {
    for (path, &(value, draw)) in paths.iter().zip(vals) {
        t.nodes[0].visits -= 1;
        for &i in &path[1..] {
            let n = &mut t.nodes[i as usize];
            n.visits -= 1;
            n.value_sum -= 1.0;
        }
        let mut v = value;
        for &i in path.iter().rev() {
            let n = &mut t.nodes[i as usize];
            n.visits += 1;
            n.value_sum += v;
            n.draw_sum += draw;
            v = -v;
        }
    }
}
