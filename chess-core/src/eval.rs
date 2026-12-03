//! Board.evaluate_material_tactical from chess_logic.py (centipawns, White's view).
use crate::rules::{is_white_piece, Board};

pub fn piece_value(upper: u8) -> i32 {
    match upper {
        b'P' => 100,
        b'N' => 320,
        b'B' => 330,
        b'R' => 500,
        b'Q' => 900,
        b'K' => 20000,
        _ => 0,
    }
}

// Tables as written in chess_logic.py: row 0 = rank 8. White square idx reads T[(7-r)*8+f].
#[rustfmt::skip]
const PST_P: [i32; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 27, 27, 10,  5,  5,
     0,  0,  0, 24, 24,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
];
#[rustfmt::skip]
const PST_N: [i32; 64] = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
];
#[rustfmt::skip]
const PST_B: [i32; 64] = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
];
#[rustfmt::skip]
const PST_R: [i32; 64] = [
      0,  0,  0,  0,  0,  0,  0,  0,
      5, 10, 10, 10, 10, 10, 10,  5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      0,  0,  0,  5,  5,  0,  0,  0,
];
#[rustfmt::skip]
const PST_Q: [i32; 64] = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
];
#[rustfmt::skip]
const PST_K_MG: [i32; 64] = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
];
#[rustfmt::skip]
const PST_K_EG: [i32; 64] = [
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50,
];

/// Value of the flipped table (index a1 = 0) at `idx`.
#[inline]
fn pst(t: &[i32; 64], idx: usize) -> i32 {
    t[(7 - (idx >> 3)) * 8 + (idx & 7)]
}

#[inline]
fn mirror(idx: usize) -> usize {
    (7 - (idx >> 3)) * 8 + (idx & 7)
}

pub fn evaluate(b: &Board) -> i32 {
    let mut score = 0i32;
    let (mut wb, mut bb, mut npm) = (0, 0, 0);
    let (mut wk, mut bk) = (None, None);
    for (idx, &p) in b.squares.iter().enumerate() {
        if p == 0 {
            continue;
        }
        let pu = p.to_ascii_uppercase();
        let val = piece_value(pu);
        let table = match pu {
            b'P' => &PST_P,
            b'N' => &PST_N,
            b'B' => &PST_B,
            b'R' => &PST_R,
            b'Q' => &PST_Q,
            _ => &PST_K_MG, // unused: kings are handled below
        };
        if is_white_piece(p) {
            if pu == b'K' {
                wk = Some(idx);
                continue;
            }
            score += val + pst(table, idx);
            wb += (pu == b'B') as i32;
        } else {
            if pu == b'K' {
                bk = Some(idx);
                continue;
            }
            score -= val + pst(table, mirror(idx));
            bb += (pu == b'B') as i32;
        }
        if pu != b'P' {
            npm += val;
        }
    }
    let king = if npm <= 2600 { &PST_K_EG } else { &PST_K_MG };
    if let Some(i) = wk {
        score += pst(king, i);
    }
    if let Some(i) = bk {
        score -= pst(king, mirror(i));
    }
    if wb >= 2 {
        score += 30;
    }
    if bb >= 2 {
        score -= 30;
    }
    score + if b.white_to_move { 10 } else { -10 }
}
