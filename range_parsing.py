import json
import os
import re
import csv
from typing import Dict, List, Optional, Tuple

CARD_RE = re.compile(r"^[2-9TJQKA][shdc]$")          # e.g., 'As', '4d'
BETLIKE_RE  = re.compile(r"^(Bet|Raise|AllIn)\(\d+\)$")  # Bet(9), Raise(32), AllIn(158)
GAME_ID_RE = re.compile(r"game_(\d+)_gto")

def is_board_card(token: str) -> bool:
    return CARD_RE.match(token) is not None

def is_action(token: str) -> bool:
    if token in {"Check", "Call", "Fold"}:
        return True
    return BETLIKE_RE.match(token) is not None

def normalize_action(token: str) -> str:
    """Collapse actions to {CHECK, CALL, BET, FOLD} (sizes ignored).
       Bet(...), Raise(...), AllIn(...) -> BET
    """
    if token == "Check":
        return "CHECK"
    if token == "Call":
        return "CALL"
    if token == "Fold":
        return "FOLD"
    if BETLIKE_RE.match(token):
        return "BET"
    return token.upper()

def load_mapping(folder: str) -> List[dict]:
    with open(os.path.join(folder, "mapping.json"), "r") as f:
        return json.load(f)

def find_last_board_index(seq: List[str]) -> int:
    last_idx = -1
    for i, t in enumerate(seq):
        if is_board_card(t):
            last_idx = i
    return last_idx

def post_river_actions(seq: List[str]) -> List[str]:
    """Return action tokens strictly after the last board card (river)."""
    last_board = find_last_board_index(seq)
    tail = seq[last_board + 1 :] if last_board >= 0 else seq[:]
    return [t for t in tail if is_action(t)]

def whose_turn_on_river(seq: List[str], hero_in_position: bool) -> str:
    """Determine whose turn it is now on the river."""
    actions = post_river_actions(seq)
    first_actor = "OPP" if hero_in_position else "HERO"
    if len(actions) % 2 == 0:
        return first_actor
    else:
        return "HERO" if first_actor == "OPP" else "OPP"

def parse_game_id_from_folder(folder: str) -> Optional[int]:
    m = GAME_ID_RE.search(folder)
    return int(m.group(1)) if m else None

def extract_first_river_action_from_csv(game_id: int, csv_path: str = "data.csv") -> Optional[str]:
    """
    Extract the first river action for the given game_id from data.csv.
    Ignores bet sizes and reduces to CHECK / CALL / BET (including ALLIN/RAISE).
    """
    def first_action_type(cell: str) -> Optional[str]:
        if not cell:
            return None
        m = re.search(r"\(\s*\d+\s*,\s*([A-Z]+)", cell)
        if not m:
            return None
        act = m.group(1).upper()
        if act in {"BET", "RAISE", "ALLIN"}:
            return "BET"
        if act in {"CHECK", "CALL", "FOLD"}:
            return act
        return None

    with open(csv_path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                gid = int(row["game_id"])
            except Exception:
                continue
            if gid == game_id:
                return first_action_type(row.get("river_actions", ""))
    return None

def _hero_action_index_in_seq(seq: List[str], hero_in_position: bool) -> Optional[int]:
    """
    Find the index in `seq` of the HERO's river action token at this node,
    assuming filtering has already guaranteed len(actions) == required_len and OPP to act now.
    For OOP: hero action is the 1st river action.
    For IP:  hero action is the 2nd river action.
    """
    last_board = find_last_board_index(seq)
    k = 2 if hero_in_position else 1
    count = 0
    for i in range(last_board + 1, len(seq)):
        if is_action(seq[i]):
            count += 1
            if count == k:
                return i
    return None

def get_opponent_response_triples(
    folder: str, hero_in_position: bool, csv_path: str = "data.csv"
) -> List[Tuple[List[str], str, str]]:
    """
    Returns a list of triples:
        (prefix_sequence, hero_action, strategy_file)

    - OOP (unchanged):
        * exactly 1 river action (HERO first), actor now OPP.
    - IP (CSV-filtered):
        * exactly 2 river actions (OPP then HERO), actor now OPP.
        * CSV must provide first river action (CHECK/CALL/BET incl. ALLIN/RAISE).
        * If CSV lookup fails -> return [].
    """
    mapping = load_mapping(folder)
    required_len = 2 if hero_in_position else 1

    # CSV filter for IP; return [] on failure
    csv_first_action_norm: Optional[str] = None
    if hero_in_position:
        gid = parse_game_id_from_folder(folder)
        if gid is None:
            return []
        csv_first = extract_first_river_action_from_csv(gid, csv_path=csv_path)
        if not csv_first:
            return []
        csv_first_action_norm = csv_first

    out: List[Tuple[List[str], str, str]] = []

    for entry in mapping:
        seq = entry["sequence"]
        actions = post_river_actions(seq)

        if len(actions) != required_len:
            continue
        if whose_turn_on_river(seq, hero_in_position) != "OPP":
            continue

        if hero_in_position:
            if not actions:
                continue
            opp_first = normalize_action(actions[0])  # CHECK/CALL/BET/FOLD
            if opp_first != csv_first_action_norm:
                continue
            hero_action_token = actions[1]  # hero is 2nd action when IP
        else:
            hero_action_token = actions[0]  # hero is 1st action when OOP

        hero_idx = _hero_action_index_in_seq(seq, hero_in_position)
        if hero_idx is None:
            continue
        prefix_seq = seq[:hero_idx]

        out.append((prefix_seq, hero_action_token, entry["strategy_file"]))

    return out

# Examples:
# folder = "training/finalData/gto_data/game_56_gto"
# print(get_opponent_response_triples(folder, hero_in_position=True,  csv_path="data.csv"))   # IP
# print(get_opponent_response_triples(folder, hero_in_position=False, csv_path="training/finalData/data.csv"))  # OOP
