//! Tactical helpers from nn_model.py: move prior, MVV-LVA, mate-in-1/2, capture quiescence.
use std::time::Instant;

use crate::eval::{evaluate, piece_value};
use crate::rules::{Board, Mv};

/// PIECE_VALUES_CP.get(letter.upper(), 100)
fn cp(piece: u8) -> i32 {
    match piece_value(piece.to_ascii_uppercase()) {
        0 => 100,
        v => v,
    }
}

#[inline]
fn past(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() >= d)
}

pub fn tactical_move_prior_score(b: &Board, mv: Mv) -> f64 {
    let mut score = 1.0f64;
    let moving = b.squares[mv.from as usize];
    let target = b.squares[mv.to as usize];
    if target != 0 && moving != 0 {
        score += 3.0 + (cp(target) as f64 - 0.1 * cp(moving) as f64) / 200.0;
    } else if mv.ep {
        score += 3.2;
    }
    if let Some(p) = mv.promo {
        score += match p {
            b'q' => 6.0,
            b'r' => 3.5,
            _ => 2.5,
        };
    }
    if mv.castle {
        score += 1.8;
    }
    let (tf, tr) = (mv.to & 7, mv.to >> 3);
    if (2..=5).contains(&tf) && (2..=5).contains(&tr) {
        score += 0.45;
    }
    score.max(0.1)
}

pub fn mvv_lva_key(b: &Board, mv: Mv) -> i32 {
    let mut score = match mv.promo {
        Some(b'q') => 9000,
        Some(b'r') => 5000,
        Some(b'b') => 3300,
        Some(_) => 3200,
        None => 0,
    };
    let target = b.squares[mv.to as usize];
    let moving = b.squares[mv.from as usize];
    if target != 0 {
        score += cp(target) * 10 - if moving != 0 { cp(moving) } else { 100 };
    } else if mv.ep {
        score += 900;
    }
    score
}

pub fn gives_mate(b: &Board, mv: Mv) -> bool {
    let mut c = b.clone();
    c.push(mv);
    c.in_check() && c.legal_moves().is_empty()
}

pub fn has_mate_in_1(b: &Board) -> Option<Mv> {
    b.legal_moves().into_iter().find(|&mv| gives_mate(b, mv))
}

/// After our candidate move (opponent to move): every reply allows us a mate-in-1.
pub fn is_forced_mate_in_2(child: &Board, deadline: Option<Instant>) -> bool {
    let opp = child.legal_moves();
    if opp.is_empty() || (!child.in_check() && opp.len() > 10) {
        return false;
    }
    for mv in opp {
        if past(deadline) {
            return false;
        }
        let mut after = child.clone();
        after.push(mv);
        if has_mate_in_1(&after).is_none() {
            return false;
        }
    }
    true
}

/// Negamax capture/promotion quiescence, centipawns from the side to move.
pub fn quiescence_cp(b: &Board, mut alpha: i32, beta: i32, depth_left: i32, deadline: Option<Instant>) -> i32 {
    let mut stand_pat = evaluate(b);
    if !b.white_to_move {
        stand_pat = -stand_pat;
    }
    if stand_pat >= beta {
        return beta;
    }
    if stand_pat > alpha {
        alpha = stand_pat;
    }
    if depth_left <= 0 || past(deadline) {
        return alpha;
    }
    let legal = b.legal_moves();
    if legal.is_empty() {
        return if b.in_check() { -99000 - depth_left } else { 0 };
    }
    let mut tactical: Vec<Mv> = legal.into_iter().filter(|m| m.capture || m.ep || m.promo.is_some()).collect();
    if tactical.is_empty() {
        return alpha;
    }
    // stable, descending: same order as Python's sort(reverse=True)
    tactical.sort_by_key(|&m| std::cmp::Reverse(mvv_lva_key(b, m)));
    for mv in tactical.into_iter().take(6) {
        if past(deadline) {
            break;
        }
        let mut c = b.clone();
        c.push(mv);
        let score = -quiescence_cp(&c, -beta, -alpha, depth_left - 1, deadline);
        if score >= beta {
            return beta;
        }
        if score > alpha {
            alpha = score;
        }
    }
    alpha
}
