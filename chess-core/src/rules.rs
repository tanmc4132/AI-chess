//! Chess rules: a direct port of ai-server/chess_logic.py (same move order, same edge cases).
//! Squares: index 0 = a1 .. 63 = h8. Pieces are ASCII letters ('P'..'K' white, 'p'..'k' black), 0 = empty.

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

pub const CASTLE_K: u8 = 1;
pub const CASTLE_Q: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

const KNIGHT_OFFSETS: [(i32, i32); 8] = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)];
const KING_OFFSETS: [(i32, i32); 8] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
const ROOK_DIRS: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const QUEEN_DIRS: [(i32, i32); 8] = [(-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)];
const PROMOS: [u8; 4] = [b'q', b'r', b'b', b'n'];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mv {
    pub from: u8,
    pub to: u8,
    pub promo: Option<u8>,
    pub capture: bool,
    pub ep: bool,
    pub castle: bool,
}

impl Mv {
    pub fn new(from: u8, to: u8) -> Mv {
        Mv { from, to, promo: None, capture: false, ep: false, castle: false }
    }
    pub fn policy_index(&self) -> usize {
        self.from as usize * 64 + self.to as usize
    }
    pub fn uci(&self) -> String {
        let mut s = format!("{}{}", idx_to_sq(self.from), idx_to_sq(self.to));
        if let Some(p) = self.promo {
            s.push(p as char);
        }
        s
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ongoing,
    Checkmate,
    Stalemate,
    FiftyMove,
    Insufficient,
}

impl Status {
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Ongoing => "ongoing",
            Status::Checkmate => "checkmate",
            Status::Stalemate => "stalemate",
            Status::FiftyMove => "fifty-move",
            Status::Insufficient => "insufficient",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Board {
    pub squares: [u8; 64],
    pub white_to_move: bool,
    pub castling: u8,
    pub ep: Option<u8>,
    pub halfmove: u64,
    pub fullmove: u64,
}

pub fn idx_to_sq(idx: u8) -> String {
    let f = (b'a' + (idx & 7)) as char;
    let r = (b'1' + (idx >> 3)) as char;
    format!("{f}{r}")
}

/// Like chess_logic.sq_to_idx: only the first two characters are read.
pub fn sq_to_idx(sq: &str) -> Result<u8, String> {
    let b = sq.as_bytes();
    if b.len() < 2 {
        return Err(format!("Invalid square: {sq:?}"));
    }
    let f = b[0] as i32 - b'a' as i32;
    let r = b[1] as i32 - b'1' as i32;
    if !(0..8).contains(&f) || !(0..8).contains(&r) {
        return Err(format!("Invalid square: {sq:?}"));
    }
    Ok((r * 8 + f) as u8)
}

#[inline]
pub fn is_white_piece(p: u8) -> bool {
    p.is_ascii_uppercase()
}

#[inline]
fn is_enemy(p: u8, white: bool) -> bool {
    p != 0 && (if white { p.is_ascii_lowercase() } else { p.is_ascii_uppercase() })
}

#[inline]
fn at(r: i32, f: i32) -> Option<usize> {
    if (0..8).contains(&r) && (0..8).contains(&f) {
        Some((r * 8 + f) as usize)
    } else {
        None
    }
}

/// Python str.isdigit() over ASCII text, then int(): saturating so huge clocks never panic.
fn parse_clock(s: Option<&&str>, default: u64) -> u64 {
    match s {
        Some(t) if !t.is_empty() && t.bytes().all(|c| c.is_ascii_digit()) => {
            t.bytes().fold(0u64, |acc, c| acc.saturating_mul(10).saturating_add((c - b'0') as u64))
        }
        _ => default,
    }
}

impl Board {
    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 2 {
            return Err(format!("Invalid FEN: {fen:?}"));
        }
        let rows: Vec<&str> = parts[0].split('/').collect();
        if rows.len() != 8 {
            return Err(format!("Invalid FEN board layout: {fen:?}"));
        }
        let mut squares = [0u8; 64];
        for (row_idx, row) in rows.iter().enumerate() {
            let rank = 7 - row_idx as i64;
            let mut file_idx: i64 = 0;
            for ch in row.chars() {
                if ch.is_ascii_digit() {
                    file_idx += ch as i64 - '0' as i64;
                } else if "PNBRQKpnbrqk".contains(ch) {
                    if file_idx >= 8 {
                        return Err(format!("FEN row overflow: {row:?}"));
                    }
                    squares[(rank * 8 + file_idx) as usize] = ch as u8;
                    file_idx += 1;
                } else {
                    return Err(format!("Unexpected FEN char: {ch:?}"));
                }
            }
            if file_idx != 8 {
                return Err(format!("Invalid FEN row length: {row:?}"));
            }
        }
        let white_to_move = parts[1] != "b";
        let castling_str = parts.get(2).copied().unwrap_or("-");
        let mut castling = 0u8;
        if castling_str != "-" {
            for (c, bit) in [('K', CASTLE_K), ('Q', CASTLE_Q), ('k', CASTLE_BK), ('q', CASTLE_BQ)] {
                if castling_str.contains(c) {
                    castling |= bit;
                }
            }
        }
        let ep_str = parts.get(3).copied().unwrap_or("-");
        let ep = if ep_str == "-" { None } else { Some(sq_to_idx(ep_str)?) };
        Ok(Board {
            squares,
            white_to_move,
            castling,
            ep,
            halfmove: parse_clock(parts.get(4), 0),
            fullmove: parse_clock(parts.get(5), 1),
        })
    }

    pub fn start() -> Board {
        Board::from_fen(START_FEN).expect("start FEN")
    }

    pub fn castling_str(&self) -> String {
        let mut s = String::new();
        for (c, bit) in [('K', CASTLE_K), ('Q', CASTLE_Q), ('k', CASTLE_BK), ('q', CASTLE_BQ)] {
            if self.castling & bit != 0 {
                s.push(c);
            }
        }
        s
    }

    pub fn to_fen(&self) -> String {
        let mut rows = Vec::with_capacity(8);
        for rank in (0..8).rev() {
            let mut row = String::new();
            let mut empty = 0;
            for f in 0..8 {
                let p = self.squares[rank * 8 + f];
                if p == 0 {
                    empty += 1;
                } else {
                    if empty > 0 {
                        row.push_str(&empty.to_string());
                        empty = 0;
                    }
                    row.push(p as char);
                }
            }
            if empty > 0 {
                row.push_str(&empty.to_string());
            }
            rows.push(row);
        }
        let castling = if self.castling == 0 { "-".to_string() } else { self.castling_str() };
        let ep = self.ep.map(idx_to_sq).unwrap_or_else(|| "-".to_string());
        format!(
            "{} {} {} {} {} {}",
            rows.join("/"),
            if self.white_to_move { "w" } else { "b" },
            castling,
            ep,
            self.halfmove,
            self.fullmove
        )
    }

    /// First king of that colour, like list.index().
    pub fn find_king(&self, white: bool) -> Option<usize> {
        let k = if white { b'K' } else { b'k' };
        self.squares.iter().position(|&p| p == k)
    }

    pub fn is_square_attacked(&self, sq_idx: usize, by_white: bool) -> bool {
        let sq = &self.squares;
        let r = (sq_idx >> 3) as i32;
        let f = (sq_idx & 7) as i32;
        let (pawn, kn, bi, ro, qu, ki, pr) = if by_white {
            (b'P', b'N', b'B', b'R', b'Q', b'K', r - 1)
        } else {
            (b'p', b'n', b'b', b'r', b'q', b'k', r + 1)
        };
        if (0..8).contains(&pr) {
            if f > 0 && sq[(pr * 8 + f - 1) as usize] == pawn {
                return true;
            }
            if f < 7 && sq[(pr * 8 + f + 1) as usize] == pawn {
                return true;
            }
        }
        for (dr, df) in KNIGHT_OFFSETS {
            if let Some(i) = at(r + dr, f + df) {
                if sq[i] == kn {
                    return true;
                }
            }
        }
        for (dr, df) in KING_OFFSETS {
            if let Some(i) = at(r + dr, f + df) {
                if sq[i] == ki {
                    return true;
                }
            }
        }
        for (dirs, a, b) in [(&BISHOP_DIRS, bi, qu), (&ROOK_DIRS, ro, qu)] {
            for &(dr, df) in dirs.iter() {
                let (mut nr, mut nf) = (r + dr, f + df);
                while let Some(i) = at(nr, nf) {
                    let p = sq[i];
                    if p != 0 {
                        if p == a || p == b {
                            return true;
                        }
                        break;
                    }
                    nr += dr;
                    nf += df;
                }
            }
        }
        false
    }

    /// in_check(color): None = side to move.
    pub fn in_check_color(&self, white: bool) -> bool {
        match self.find_king(white) {
            Some(k) => self.is_square_attacked(k, !white),
            None => false,
        }
    }

    pub fn in_check(&self) -> bool {
        self.in_check_color(self.white_to_move)
    }

    pub fn pseudo_legal_moves(&self) -> Vec<Mv> {
        let mut moves = Vec::with_capacity(48);
        let sq = &self.squares;
        let white = self.white_to_move;
        for idx in 0..64usize {
            let piece = sq[idx];
            if piece == 0 || is_white_piece(piece) != white {
                continue;
            }
            let r = (idx >> 3) as i32;
            let f = (idx & 7) as i32;
            let from = idx as u8;
            match piece.to_ascii_uppercase() {
                b'P' => {
                    let dir = if white { 1 } else { -1 };
                    let start_rank = if white { 1 } else { 6 };
                    let promo_rank = if white { 7 } else { 0 };
                    let nr = r + dir;
                    if (0..8).contains(&nr) {
                        let one = (nr * 8 + f) as usize;
                        if sq[one] == 0 {
                            if nr == promo_rank {
                                for p in PROMOS {
                                    moves.push(Mv { promo: Some(p), ..Mv::new(from, one as u8) });
                                }
                            } else {
                                moves.push(Mv::new(from, one as u8));
                                if r == start_rank {
                                    let two = ((r + 2 * dir) * 8 + f) as usize;
                                    if sq[two] == 0 {
                                        moves.push(Mv::new(from, two as u8));
                                    }
                                }
                            }
                        }
                        for df in [-1, 1] {
                            let nf = f + df;
                            if !(0..8).contains(&nf) {
                                continue;
                            }
                            let cap = (nr * 8 + nf) as usize;
                            let target = sq[cap];
                            if target != 0 && is_enemy(target, white) {
                                if nr == promo_rank {
                                    for p in PROMOS {
                                        moves.push(Mv { promo: Some(p), capture: true, ..Mv::new(from, cap as u8) });
                                    }
                                } else {
                                    moves.push(Mv { capture: true, ..Mv::new(from, cap as u8) });
                                }
                            } else if self.ep == Some(cap as u8) {
                                moves.push(Mv { capture: true, ep: true, ..Mv::new(from, cap as u8) });
                            }
                        }
                    }
                }
                b'N' => {
                    for (dr, df) in KNIGHT_OFFSETS {
                        if let Some(t) = at(r + dr, f + df) {
                            let target = sq[t];
                            if target == 0 || is_enemy(target, white) {
                                moves.push(Mv { capture: target != 0, ..Mv::new(from, t as u8) });
                            }
                        }
                    }
                }
                b'B' | b'R' | b'Q' => {
                    let dirs: &[(i32, i32)] = match piece.to_ascii_uppercase() {
                        b'B' => &BISHOP_DIRS,
                        b'R' => &ROOK_DIRS,
                        _ => &QUEEN_DIRS,
                    };
                    for &(dr, df) in dirs {
                        let (mut nr, mut nf) = (r + dr, f + df);
                        while let Some(t) = at(nr, nf) {
                            let target = sq[t];
                            if target == 0 {
                                moves.push(Mv::new(from, t as u8));
                            } else {
                                if is_enemy(target, white) {
                                    moves.push(Mv { capture: true, ..Mv::new(from, t as u8) });
                                }
                                break;
                            }
                            nr += dr;
                            nf += df;
                        }
                    }
                }
                b'K' => {
                    for (dr, df) in KING_OFFSETS {
                        if let Some(t) = at(r + dr, f + df) {
                            let target = sq[t];
                            if target == 0 || is_enemy(target, white) {
                                moves.push(Mv { capture: target != 0, ..Mv::new(from, t as u8) });
                            }
                        }
                    }
                    let enemy = !white;
                    let att = |s: usize| self.is_square_attacked(s, enemy);
                    if white && idx == 4 {
                        if self.castling & CASTLE_K != 0 && sq[5] == 0 && sq[6] == 0 && sq[7] == b'R'
                            && !att(4) && !att(5) && !att(6)
                        {
                            moves.push(Mv { castle: true, ..Mv::new(4, 6) });
                        }
                        if self.castling & CASTLE_Q != 0 && sq[1] == 0 && sq[2] == 0 && sq[3] == 0 && sq[0] == b'R'
                            && !att(4) && !att(3) && !att(2)
                        {
                            moves.push(Mv { castle: true, ..Mv::new(4, 2) });
                        }
                    } else if !white && idx == 60 {
                        if self.castling & CASTLE_BK != 0 && sq[61] == 0 && sq[62] == 0 && sq[63] == b'r'
                            && !att(60) && !att(61) && !att(62)
                        {
                            moves.push(Mv { castle: true, ..Mv::new(60, 62) });
                        }
                        if self.castling & CASTLE_BQ != 0 && sq[57] == 0 && sq[58] == 0 && sq[59] == 0 && sq[56] == b'r'
                            && !att(60) && !att(59) && !att(58)
                        {
                            moves.push(Mv { castle: true, ..Mv::new(60, 58) });
                        }
                    }
                }
                _ => {}
            }
        }
        moves
    }

    /// Own pieces absolutely pinned to the king: (square, pin direction).
    fn pins(&self, king_idx: usize, white: bool) -> [Option<(i32, i32)>; 64] {
        let sq = &self.squares;
        let kr = (king_idx >> 3) as i32;
        let kf = (king_idx & 7) as i32;
        let mut pins = [None; 64];
        for (dr, df) in QUEEN_DIRS {
            let orth = dr == 0 || df == 0;
            let (mut r, mut f) = (kr + dr, kf + df);
            let mut own: Option<usize> = None;
            while let Some(i) = at(r, f) {
                let p = sq[i];
                if p != 0 {
                    if is_white_piece(p) == white {
                        if own.is_some() {
                            break;
                        }
                        own = Some(i);
                    } else {
                        let u = p.to_ascii_uppercase();
                        let slider = u == b'Q' || (orth && u == b'R') || (!orth && u == b'B');
                        if let (Some(o), true) = (own, slider) {
                            pins[o] = Some((dr, df));
                        }
                        break;
                    }
                }
                r += dr;
                f += df;
            }
        }
        pins
    }

    pub fn legal_moves(&self) -> Vec<Mv> {
        let white = self.white_to_move;
        let king = self.find_king(white);
        let moves = self.pseudo_legal_moves();
        let in_check = king.map_or(false, |k| self.is_square_attacked(k, !white));
        let Some(king_idx) = king.filter(|_| !in_check) else {
            // In check or no king: test every move on a copy
            return moves
                .into_iter()
                .filter(|&mv| {
                    let mut c = self.clone();
                    c.push(mv);
                    !c.in_check_color(white)
                })
                .collect();
        };
        let kr = (king_idx >> 3) as i32;
        let kf = (king_idx & 7) as i32;
        let pins = self.pins(king_idx, white);
        let mut lifted = self.clone();
        lifted.squares[king_idx] = 0;
        moves
            .into_iter()
            .filter(|&mv| {
                let f = mv.from as usize;
                if f == king_idx {
                    !lifted.is_square_attacked(mv.to as usize, !white)
                } else if mv.ep {
                    let mut c = self.clone();
                    c.push(mv);
                    !c.in_check_color(white)
                } else if let Some((dr, df)) = pins[f] {
                    let tr = (mv.to >> 3) as i32 - kr;
                    let tf = (mv.to & 7) as i32 - kf;
                    tr * df == tf * dr
                } else {
                    true
                }
            })
            .collect()
    }

    /// Apply a move. The flags are re-derived from the board as Python's push does.
    /// Panics only if there is no piece on `from`; callers check (`py_rules` raises ValueError).
    pub fn push(&mut self, mv: Mv) {
        let f = mv.from as usize;
        let t = mv.to as usize;
        let piece = self.squares[f];
        assert!(piece != 0, "no piece on from-square");
        let target = self.squares[t];
        let ptype = piece.to_ascii_uppercase();
        let white = is_white_piece(piece);
        let is_ep = mv.ep || (ptype == b'P' && self.ep == Some(t as u8) && target == 0);
        let is_castle = mv.castle || (ptype == b'K' && (f as i32 - t as i32).abs() == 2);
        let is_capture = mv.capture || target != 0 || is_ep;

        self.squares[f] = 0;
        self.squares[t] = match (mv.promo, ptype) {
            (Some(p), b'P') => {
                if white {
                    p.to_ascii_uppercase()
                } else {
                    p.to_ascii_lowercase()
                }
            }
            _ => piece,
        };
        if is_ep {
            let cap = if white { t - 8 } else { t + 8 };
            self.squares[cap] = 0;
        }
        if is_castle {
            match t {
                6 => {
                    self.squares[7] = 0;
                    self.squares[5] = b'R';
                }
                2 => {
                    self.squares[0] = 0;
                    self.squares[3] = b'R';
                }
                62 => {
                    self.squares[63] = 0;
                    self.squares[61] = b'r';
                }
                58 => {
                    self.squares[56] = 0;
                    self.squares[59] = b'r';
                }
                _ => {}
            }
        }
        self.ep = if ptype == b'P' && (t as i32 - f as i32).abs() == 16 { Some(((f + t) / 2) as u8) } else { None };
        if self.castling != 0 {
            let mut c = self.castling;
            if ptype == b'K' {
                c &= if white { !(CASTLE_K | CASTLE_Q) } else { !(CASTLE_BK | CASTLE_BQ) };
            }
            if f == 0 || t == 0 {
                c &= !CASTLE_Q;
            }
            if f == 7 || t == 7 {
                c &= !CASTLE_K;
            }
            if f == 56 || t == 56 {
                c &= !CASTLE_BQ;
            }
            if f == 63 || t == 63 {
                c &= !CASTLE_BK;
            }
            self.castling = c;
        }
        if ptype == b'P' || is_capture {
            self.halfmove = 0;
        } else {
            self.halfmove = self.halfmove.saturating_add(1);
        }
        if !white {
            self.fullmove = self.fullmove.saturating_add(1);
        }
        self.white_to_move = !white;
    }

    fn is_insufficient_material(&self) -> bool {
        let mut minors: Vec<(u8, usize)> = Vec::new();
        for (idx, &p) in self.squares.iter().enumerate() {
            if p == 0 || p == b'K' || p == b'k' {
                continue;
            }
            if matches!(p.to_ascii_uppercase(), b'P' | b'R' | b'Q') {
                return false;
            }
            minors.push((p, idx));
        }
        if minors.len() <= 1 {
            return true;
        }
        if minors.len() == 2 {
            let ((p1, i1), (p2, i2)) = (minors[0], minors[1]);
            if p1.to_ascii_uppercase() == b'B' && p2.to_ascii_uppercase() == b'B' && is_white_piece(p1) != is_white_piece(p2) {
                return (((i1 >> 3) + (i1 & 7)) & 1) == (((i2 >> 3) + (i2 & 7)) & 1);
            }
        }
        false
    }

    pub fn status(&self, legal: &[Mv]) -> Status {
        if legal.is_empty() {
            return if self.in_check() { Status::Checkmate } else { Status::Stalemate };
        }
        if self.halfmove >= 100 {
            return Status::FiftyMove;
        }
        if self.is_insufficient_material() {
            return Status::Insufficient;
        }
        Status::Ongoing
    }

    /// SAN like chess_logic.move_to_san (uci() when there is no piece on from).
    pub fn san(&self, mv: Mv, legal: &[Mv]) -> String {
        let piece = self.squares[mv.from as usize];
        if piece == 0 {
            return mv.uci();
        }
        let ptype = piece.to_ascii_uppercase();
        let from_sq = idx_to_sq(mv.from);
        let to_sq = idx_to_sq(mv.to);
        let is_castle = mv.castle || (ptype == b'K' && (mv.from as i32 - mv.to as i32).abs() == 2);
        let mut san = if is_castle {
            if mv.to & 7 == 6 { "O-O".to_string() } else { "O-O-O".to_string() }
        } else if ptype == b'P' {
            let is_cap = mv.capture || self.squares[mv.to as usize] != 0 || self.ep == Some(mv.to);
            let mut s = if is_cap { format!("{}x{}", &from_sq[..1], to_sq) } else { to_sq.clone() };
            if let Some(p) = mv.promo {
                s.push('=');
                s.push(p.to_ascii_uppercase() as char);
            }
            s
        } else {
            let ambiguous: Vec<&Mv> = legal
                .iter()
                .filter(|m| m.from != mv.from && m.to == mv.to && self.squares[m.from as usize] == piece)
                .collect();
            let mut disamb = String::new();
            if !ambiguous.is_empty() {
                let same_file = ambiguous.iter().any(|m| m.from & 7 == mv.from & 7);
                let same_rank = ambiguous.iter().any(|m| m.from >> 3 == mv.from >> 3);
                disamb = if !same_file {
                    from_sq[..1].to_string()
                } else if !same_rank {
                    from_sq[1..2].to_string()
                } else {
                    from_sq.clone()
                };
            }
            let is_cap = mv.capture || self.squares[mv.to as usize] != 0;
            format!("{}{}{}{}", ptype as char, disamb, if is_cap { "x" } else { "" }, to_sq)
        };
        let mut child = self.clone();
        child.push(mv);
        if child.in_check() {
            san.push(if child.legal_moves().is_empty() { '#' } else { '+' });
        }
        san
    }

    /// Zobrist hash of squares + side to move + castling + ep (the NN cache key).
    pub fn zobrist(&self) -> u64 {
        let z = &*ZOBRIST;
        let mut h = 0u64;
        for (i, &p) in self.squares.iter().enumerate() {
            if p != 0 {
                h ^= z.piece[piece_index(p)][i];
            }
        }
        if self.white_to_move {
            h ^= z.white;
        }
        h ^= z.castling[self.castling as usize & 15];
        if let Some(e) = self.ep {
            h ^= z.ep[e as usize];
        }
        h
    }
}

/// Plane index 0..11 in the order P N B R Q K p n b r q k (PIECE_TO_PLANE).
pub fn piece_index(p: u8) -> usize {
    let base = match p.to_ascii_uppercase() {
        b'P' => 0,
        b'N' => 1,
        b'B' => 2,
        b'R' => 3,
        b'Q' => 4,
        _ => 5,
    };
    if is_white_piece(p) { base } else { base + 6 }
}

struct Zobrist {
    piece: [[u64; 64]; 12],
    white: u64,
    castling: [u64; 16],
    ep: [u64; 64],
}

static ZOBRIST: std::sync::LazyLock<Zobrist> = std::sync::LazyLock::new(|| {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        // splitmix64: fixed seed, so keys are the same in every process
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut z = Zobrist { piece: [[0; 64]; 12], white: 0, castling: [0; 16], ep: [0; 64] };
    for p in z.piece.iter_mut() {
        for v in p.iter_mut() {
            *v = next();
        }
    }
    z.white = next();
    for v in z.castling.iter_mut().skip(1) {
        *v = next();
    }
    for v in z.ep.iter_mut() {
        *v = next();
    }
    z
});

/// 18x8x8 planes (chess_logic.board_to_tensor_planes) written into `out` (len 1152, zeroed by caller).
pub fn encode_into(b: &Board, out: &mut [f32]) {
    for (i, &p) in b.squares.iter().enumerate() {
        if p != 0 {
            out[piece_index(p) * 64 + i] = 1.0;
        }
    }
    let mut fill = |plane: usize| out[plane * 64..plane * 64 + 64].fill(1.0);
    if b.white_to_move {
        fill(12);
    }
    for (k, bit) in [CASTLE_K, CASTLE_Q, CASTLE_BK, CASTLE_BQ].into_iter().enumerate() {
        if b.castling & bit != 0 {
            fill(13 + k);
        }
    }
    if let Some(e) = b.ep {
        out[17 * 64 + e as usize] = 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perft(b: &Board, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let moves = b.legal_moves();
        if depth == 1 {
            return moves.len() as u64;
        }
        moves
            .into_iter()
            .map(|m| {
                let mut c = b.clone();
                c.push(m);
                perft(&c, depth - 1)
            })
            .sum()
    }

    #[test]
    fn perft_suite() {
        let cases: &[(&str, &[u64])] = &[
            (START_FEN, &[20, 400, 8902, 197281]),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &[48, 2039, 97862]),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43238]),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9467]),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62379]),
            ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", &[46, 2079, 89890]),
        ];
        for (fen, counts) in cases {
            let b = Board::from_fen(fen).unwrap();
            for (d, &n) in counts.iter().enumerate() {
                assert_eq!(perft(&b, d as u32 + 1), n, "{fen} depth {}", d + 1);
            }
        }
    }

    #[test]
    fn fen_round_trip_and_errors() {
        let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
        assert_eq!(Board::from_fen(fen).unwrap().to_fen(), fen);
        for bad in ["", "8/8 w", "9/8/8/8/8/8/8/8 w", "x7/8/8/8/8/8/8/8 w", "8/8/8/8/8/8/8/8 w - z9"] {
            assert!(Board::from_fen(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn san_examples() {
        let b = Board::from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4").unwrap();
        let legal = b.legal_moves();
        let m = *legal.iter().find(|m| m.uci() == "h5f7").unwrap();
        assert_eq!(b.san(m, &legal), "Qxf7#");
    }
}
