import os
import shlex
import subprocess
from typing import Dict, List, Union, Optional
import json
import re
import pandas as pd
from pathlib import Path
from collections import defaultdict
import shutil

# 1) Point this to your compiled binary
# Example relative path based on your message:
#   postflop_solver/target/release/examples/solve
SOLVER_BIN = "postflop_solver/target/release/examples/solve"


def _extend_flag(cmd: List[str], flag: str, value: Optional[Union[str, int, float]]) -> None:
    """Append a flag and its value to the command if value is not None/empty."""
    if value is None:
        return
    v = str(value).strip()
    if v == "":
        return
    cmd.extend([flag, v])


def build_solver_command(params: Dict[str, Union[str, int, float]]) -> List[str]:
    """
    Build the command-line for the solver from a parameter dictionary.

    Expected keys (all strings unless noted):
      flop, turn, river,
      oop_range, ip_range,
      preflop_line,
      flop_bet_sizes, turn_bet_sizes, river_bet_sizes,
      starting_pot (int/float), effective_stack (int/float),
      lock_player (int), lock_path, lock_strategy,
      folder_path, scenario, our_hand
    """
    cmd: List[str] = [SOLVER_BIN]

    key_to_flag = {
        "flop": "--flop",
        "turn": "--turn",
        "river": "--river",
        "oop_range": "--oop-range",
        "ip_range": "--ip-range",
        "preflop_line": "--preflop-line",
        "flop_bet_sizes": "--flop-bet-sizes",
        "turn_bet_sizes": "--turn-bet-sizes",
        "river_bet_sizes": "--river-bet-sizes",
        "starting_pot": "--starting-pot",
        "effective_stack": "--effective-stack",
        "lock_player": "--lock-player",
        "lock_path": "--lock-path",
        "lock_strategy": "--lock-strategy",
        "folder_path": "--folder-path",
        "scenario": "--scenario",
        "our_hand": "--our-hand",
    }

    for key, flag in key_to_flag.items():
        _extend_flag(cmd, flag, params.get(key))

    return cmd


def run_solver(params: Dict[str, Union[str, int, float]]) -> int:
    """
    Run the solver with the given params.
    Returns the solver's exit code.
    """
    # Build command
    cmd = build_solver_command(params)

    # Check binary exists
    if not os.path.exists(SOLVER_BIN):
        print(f"[WARN] Solver binary not found at: {SOLVER_BIN}")
        print("       Please update SOLVER_BIN at the top of this file to the correct path.")
        print("       Command that would have been run:\n", " ".join(shlex.quote(part) for part in cmd))
        return 127

    # Echo the exact command
    pretty_cmd = " ".join(shlex.quote(part) for part in cmd)
    print("[INFO] Running solver command:")
    print(pretty_cmd)
    print("-" * 80)

    # Stream output live
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    # Print solver output line-by-line
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")

    proc.wait()
    print("-" * 80)
    print(f"[INFO] Solver finished with exit code {proc.returncode}")
    return proc.returncode

# Matches Bet(6), Raise(2.5), case-insensitive
BET_TOKEN_RE = re.compile(r'(?i)^(bet|raise)\((\d+(?:\.\d+)?)\)$')
# Matches already-normalized sizes like 2bb or 2.5bb
BB_TOKEN_RE  = re.compile(r'(?i)^\d+(?:\.\d+)?bb$')

def make_regex_key(line: str) -> str:
    """
    Turn a literal key like 'CO/bet(6)/BTN/call/CO.txt' into a regex that matches
    any 'xbb' in place of 'bet(x)' (and optionally 'xbb' itself).
    """
    tokens = line.split('/')
    regex_tokens = []
    for t in tokens:
        lower = t.lower()
        if BET_TOKEN_RE.match(t) or BB_TOKEN_RE.match(t):
            # Allow ANY numeric size in 'xbb' form
            regex_tokens.append(r'\d+(?:\.\d+)?bb')
        elif lower in ('check', 'call'):
            regex_tokens.append(r'(?:check|call)')
        else:
            # Escape everything else so dots, slashes, etc. are literal
            regex_tokens.append(re.escape(t))
    # Anchor to full string
    return '^' + '/'.join(regex_tokens) + '$'

def regex_dict_lookup(d: dict, pattern: str):
    """
    Return the first value whose key fully matches the regex `pattern`.
    """
    rx = re.compile(pattern, re.IGNORECASE)
    for k, v in d.items():
        if rx.fullmatch(k):
            return v
    return None

def get_preflop_range(pos1: str, pos2: str, move_sequence: List[str]):
    """
    Get preflop ranges for two positions based on a move sequence.
    Accepts Bet(x)/Raise(y) and matches any 'xbb' key in the JSON.
    """
    # Build the alternating action line using the raw tokens
    if move_sequence[0].lower() == "call":
        new_sequence = ["Bet(2)"] + move_sequence[1:]
    else:
        new_sequence = move_sequence

    parts = []
    for i, action in enumerate(new_sequence):
        actor = pos1 if i % 2 == 0 else pos2
        parts.append(f"{actor}/{action.lower()}/")

    action_line = "".join(parts)
    line1 = action_line + f"{pos1}.txt"
    line2 = action_line + f"{pos2}.txt"

    with open("postflop_solver/data/preflop_ranges.json", "r") as f:
        data = json.load(f)

    # Build regex patterns that allow any 'xbb' for Bet(x)/Raise(y) (and xbb itself)
    pattern_line1 = make_regex_key(line1)
    pattern_line2 = make_regex_key(line2)

    # Debug prints (literal keys + regex patterns)
    print("literal line1:", line1)
    print("literal line2:", line2)
    print("regex   line1:", pattern_line1)
    print("regex   line2:", pattern_line2)

    # Regex-based lookup
    range1 = regex_dict_lookup(data, pattern_line1) or ["Range not found"]
    range2 = regex_dict_lookup(data, pattern_line2) or ["Range not found"]

    postflop_order = {
        "SB": 0,
        "BB": 1,
        "UTG": 2,
        "HJ": 3,
        "CO": 4,
        "BTN": 5,
    }

    if postflop_order[pos1] < postflop_order[pos2]:
        return [prune_range(range1[0]), prune_range(range2[0])]
    return [prune_range(range2[0]), prune_range(range1[0])]

TUPLE_RE = re.compile(r'\(\s*\d+\s*,\s*([A-Z]+)\s*(?:,\s*([0-9]+))?\s*\)')

def parse_preflop_actions(preflop_str: str) -> List[str]:
    """
    Input example:
      "1. (3,FOLD);(4,FOLD);(5,RAISE,6);(0,CALL);(1,FOLD);(2,FOLD) 2. (5,CALL)"
    Output:
      ["Fold", "Fold", "Bet(6)", "Call", "Fold", "Fold", "Call"]
    Notes:
      - Replaces RAISE -> Bet, preserving amount if present.
      - Keeps chronological order across numbered lines.
      - Gracefully handles CHECK and other actions if they appear.
    """
    moves: List[str] = []
    for action, amt in TUPLE_RE.findall(preflop_str or ""):
        a = action.upper()
        if a in ("RAISE", "BET"):
            moves.append(f"Bet({amt})" if amt else "Bet")
        elif a == "CALL":
            moves.append("Call")
        elif a == "FOLD":
            moves.append("Fold")
        elif a == "CHECK":
            moves.append("Check")
        else:
            # Fallback for any unexpected action (e.g., ALLIN) with optional amount
            moves.append(a.title() + (f"({amt})" if amt else ""))
    return moves

_ACTION_TUPLE_RE = re.compile(r'\(\s*\d+\s*,\s*([A-Z]+)\s*(?:,\s*([0-9]+))?\s*\)')

def _parse_actions(street_str: str) -> List[str]:
    """Parse a street's '(seat,ACTION[,amount])' tuples into simple action tokens.
       - RAISE/BET -> 'Bet(amount)' (amount optional)
       - CALL -> 'Call', CHECK -> 'Check', FOLD -> 'Fold'
       - Unknowns -> TitleCase + optional (amount)
    """
    actions: List[str] = []
    for a, amt in _ACTION_TUPLE_RE.findall(street_str or ""):
        au = a.upper()
        if au in ("RAISE", "BET"):
            actions.append(f"Bet({amt})" if amt else "Bet")
        elif au == "CALL":
            actions.append("Call")
        elif au == "CHECK":
            actions.append("Check")
        elif au == "FOLD":
            actions.append("Fold")
        else:
            actions.append(au.title() + (f"({amt})" if amt else ""))
    return actions

def build_postflop_sequence(
    flop_actions: str,
    turn_actions: str,
    river_actions: str,
    turn_board: str,
    river_board: str,
) -> List[str]:
    """
    Returns a single list starting from the flop actions, then the *turn card*,
    then turn actions, then the *river card*, then river actions.

    Example (row 1):
      flop_actions -> ["Check","Bet(20)","Call"]
      turn_board   -> "3d"
      turn_actions -> ["Check","Bet(28)","Bet(60)","Bet(92)","Call"]
      river_board  -> "7c"
      river_actions-> ["Check","Check"]

      Output:
      ["Check","Bet(20)","Call","3d","Check","Bet(28)","Bet(60)","Bet(92)","Call","7c","Check","Check"]
    """
    seq: List[str] = []
    seq += _parse_actions(flop_actions)
    if (turn_board or "").strip():
        # turn_board should be a single card like "3d"
        # (If it ever contains extra whitespace, keep it as one token.)
        seq.append(turn_board.strip())
    seq += _parse_actions(turn_actions)
    if (river_board or "").strip():
        seq.append(river_board.strip())
    seq += _parse_actions(river_actions)
    return seq

def prune_range(range):
    hands = range.split(",")
    pruned_hands = [h for h in hands if not h.endswith(":0.0")]
    return ",".join(pruned_hands)

def compute_pot(actions):
    """
    actions: list of strings starting from UTG (seat 2) and possibly spanning multiple laps,
             e.g. ['Fold','Fold','Call','Bet(6)','Fold','Fold','Call'].
    Seats: 0=SB, 1=BB, 2=UTG, 3, 4, 5, then wrap.
    """
    pot = 3                     # SB (1) + BB (2)
    current_bet = 2             # big blind size
    contributions = [0]*6
    contributions[0] = 1        # SB
    contributions[1] = 2        # BB

    seat = 2  # start with UTG
    for action in actions:
        if action == 'Fold':
            seat = (seat + 1) % 6
            continue
        if action == 'Call':
            delta = max(0, current_bet - contributions[seat])
            pot += delta
            contributions[seat] += delta
        elif action.startswith('Bet(') and action.endswith(')'):
            amt = int(action[4:-1])
            delta = max(0, amt - contributions[seat])
            pot += delta
            contributions[seat] += delta
            current_bet = amt
        seat = (seat + 1) % 6

    return pot

def sort_preflop_positions(positions):
    """
    Sorts a list of poker positions according to 6-max preflop move order.
    Example: ["CO", "HJ"] -> ["HJ", "CO"]
    """
    preflop_order = {
        "UTG": 0,
        "HJ": 1,
        "CO": 2,
        "BTN": 3,
        "SB": 4,
        "BB": 5
    }
    
    return sorted(positions, key=lambda pos: preflop_order[pos])

def parse_output(pattern_sequence, folder_path="test"):
    """
    Parse the solver outputs in `folder_path` and print files whose action list
    matches the provided `pattern_sequence` on the first len(pattern_sequence) items.

    Matching rules:
      - Any token in pattern like 'Bet(...)' or 'Raise(...)' becomes a wildcard
        that matches either Bet(...) or Raise(...) with ANY integer/float amount,
        optional 'bb' suffix, and arbitrary spacing (case-insensitive).
      - All other tokens are matched literally (case-insensitive exact string).
    """

    # --- helpers (kept inside the function as requested) ---
    BET_OR_RAISE_RE = re.compile(
        r'(?i)^(?:bet|raise)\(\s*\d+(?:\.\d+)?\s*(?:bb)?\s*\)$'
    )

    def _is_bet_or_raise_token(tok: str) -> bool:
        """Detect if the *pattern* token represents a bet/raise (e.g., 'Bet(2)')"""
        t = tok.strip()
        # Treat any token starting with bet( or raise( as the wildcard class.
        return t.lower().startswith("bet(") or t.lower().startswith("raise(")

    def _compile_pattern_token(tok):
        """
        Convert a pattern token into either:
          - the BET/RAISE wildcard regex; or
          - a case-insensitive exact string regex for literals like 'Check', 'Call', '3d'.
        """
        if _is_bet_or_raise_token(tok):
            return BET_OR_RAISE_RE
        # Escape literal and add anchors; use case-insensitive.
        return re.compile(rf'(?i)^{re.escape(tok.strip())}$')

    def _fullmatch(token: str, pat) -> bool:
        """Return True if `token` matches compiled regex `pat`."""
        return bool(pat.fullmatch(token.strip()))

    # Compile the user-provided pattern sequence
    compiled_pattern = [_compile_pattern_token(tok) for tok in pattern_sequence]

    count = 0
    total = 0
    files = []

    for filename in sorted(os.listdir(folder_path)):
        if not (filename.startswith("actions_") and filename.endswith(".json")):
            continue

        file_path = os.path.join(folder_path, filename)
        try:
            with open(file_path, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"{filename}: error reading json -> {e}")
            continue

        total += 1

        if "parsed_prev_action_line" not in data:
            print(f"{filename}: 'parsed_prev_action_line' not found")
            continue

        move_sequence = data["parsed_prev_action_line"]
        if len(move_sequence) < len(compiled_pattern):
            # Not enough actions to compare
            continue

        first_n = move_sequence[:len(compiled_pattern)]
        if all(_fullmatch(tok, pat) for tok, pat in zip(first_n, compiled_pattern)):
            print(f"{filename}: {move_sequence}")
            files.append((filename, move_sequence))
            count += 1

    print(f"{count} total files processed (matched pattern)")
    print(f"{total} total files attempted")
    return files

def save_strategies_and_mapping(pairs, dest_folder_name,
                                src_dir="test",
                                gto_root="training/finalData/gto_data",
                                mapping_basename="mapping.json"):
    """
    pairs: list[tuple[str, list[str]]]
        E.g. [('actions_35.json', ['Check', 'Check', 'Jd', 'Check', 'Bet(4)', 'Call', 'Td', 'Check']), ...]
    dest_folder_name: str
        Subfolder to create under gto_root where strategy files will be copied.
    src_dir: str
        Folder containing the original actions_*.json and strategy_*.json files (default: "test").
    gto_root: str
        Root folder for output (default: "gto_data").
    mapping_basename: str
        Filename for the reference mapping JSON (default: "mapping.json").

    Behavior:
      - For each actions_N.json, finds strategy_N.json in src_dir and copies it to gto_root/dest_folder_name/.
      - Creates a mapping JSON that maps the action sequence to the strategy file name saved.
    Returns:
      dict with paths and counts.
    """
    src_dir = Path(src_dir)
    out_dir = Path(gto_root) / dest_folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Helper: extract the numeric suffix from "actions_35.json" -> "35"
    def _extract_id(actions_filename: str) -> str:
        # Robust: split on non-digits and grab last digit-run
        stem = Path(actions_filename).stem  # actions_35
        # Expect format actions_<id>
        if "_" in stem:
            return stem.split("_", 1)[1]
        # Fallback: try to strip non-digits
        import re
        m = re.findall(r"(\d+)", stem)
        if not m:
            raise ValueError(f"Could not parse numeric id from {actions_filename}")
        return m[-1]

    # We’ll build a mapping from tuple(move_sequence) -> list of strategy filenames saved
    seq_to_files = defaultdict(list)

    copied = 0
    missing = []
    for actions_filename, seq in pairs:
        try:
            _id = _extract_id(actions_filename)
        except ValueError:
            missing.append((actions_filename, "bad_id"))
            continue

        strategy_src = src_dir / f"strategy_{_id}.json"
        if not strategy_src.exists():
            missing.append((actions_filename, "strategy_missing"))
            continue

        # Copy to destination, keep same filename
        strategy_dst = out_dir / strategy_src.name
        shutil.copy2(strategy_src, strategy_dst)
        copied += 1

        # Canonicalize the sequence as a tuple so it's hashable; keep raw list in JSON later
        key = tuple(seq)
        if strategy_dst.name not in seq_to_files[key]:
            seq_to_files[key].append(strategy_dst.name)

    # Build a JSON-serializable mapping:
    # [
    #   {"sequence": ["Check", "Bet(4)", ...], "strategy_files": ["strategy_35.json", ...]},
    #   ...
    # ]
    mapping_list = [
        {"sequence": list(seq_tuple), "strategy_file": files[0]}
        for seq_tuple, files in seq_to_files.items()
    ]

    mapping_path = out_dir / mapping_basename
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(mapping_list, f, indent=2, ensure_ascii=False)

    return {
        "output_dir": str(out_dir),
        "mapping_file": str(mapping_path),
        "copied_count": copied,
        "missing": missing,  # list of (actions_filename, reason)
    }

if __name__ == "__main__":
    df = pd.read_csv('training/finalData/data.csv')
    for row in range(545):
        # row = 2  # Change this to test different rows
        id = df.loc[row, "game_id"]
        print(f"Processing row {row} with id {id}")
        preflop_line = df.loc[row, "preflop_actions"]

        preflop = parse_preflop_actions(preflop_line)
        print(preflop)
        pot = compute_pot(preflop)
        print("Preflop Actions:", preflop)
        two_player_actions = [a for a in preflop if a != 'Fold']
        print("Two-player Actions:", two_player_actions)
        print("Preflop Pot:", pot)

        # flop = "1. (5,CHECK);(0,RAISE,20) 2. (5,CALL)"
        # turn = "1. (5,CHECK);(0,RAISE,28) 2. (5,RAISE,60);(0,RAISE,92) 3. (5,CALL)"
        # river = "1. (5,CHECK);(0,CHECK)"

        flop = df.loc[row, "flop_actions"]
        turn = df.loc[row, "turn_actions"]
        # river = df.loc[row, "river_actions"]
        river = ""
        fb = df.loc[row, "flop_board"].replace(" ", "")
        tb, rb = df.loc[row, "turn_board"], df.loc[row, "river_board"]
        pos1, pos2 = sort_preflop_positions([df.loc[row, "pos_1"], df.loc[row, "pos_2"]])
        our_hand = df.loc[row, "cards_pos1"].replace(" ", "")
        print("Our Hand:", our_hand)
        print(fb, tb, rb)
        print(pos1, pos2)

        postflop_seq = build_postflop_sequence(flop, turn, river, tb, rb)
        print(postflop_seq)

        oop_range, ip_range = get_preflop_range(pos1, pos2, two_player_actions)
        print("IP Range:", ip_range)
        print("OOP Range:", oop_range)
        

        # postflop_solver/target/release/examples/solve --flop Js4d5d --turn Jd --river 8s --oop-range AsAh --ip-range KsKh --preflop-line OOP/2.3bb/IP/call --flop-bet-sizes 50% --turn-bet-sizes 0% --river-bet-sizes 45% --starting-pot 11 --effective-stack 97 --lock-player 1 --lock-path '' --lock-strategy "" --folder-path gto_tmp --scenario OOP/2.3bb/IP/call/OOP/4bb/IP/call/OOP/check/IP/check/OOP/check/IP/5bb --our-hand AhKs
        spot = {
            "flop": fb,
            "turn": tb,
            "river": rb,
            "oop_range": prune_range(oop_range),
            "ip_range": prune_range(ip_range),
            "preflop_line": "OOP/2.3bb/IP/call",
            "flop_bet_sizes": "50%",
            "turn_bet_sizes": "50%",
            "river_bet_sizes": "50%",
            "starting_pot": pot,
            "effective_stack": 200,
            "lock_player": '',
            "lock_path": '',
            "lock_strategy": "",
            "folder_path": "test",
            "scenario": "OOP/2.3bb/IP/call/OOP/4bb/IP/call/OOP/check/IP/check/OOP/check/IP/5bb",
            "our_hand": our_hand,
        }

        run_solver(spot)

        correct_files = parse_output(postflop_seq)
        print("Matched files:", correct_files)
        folder = "game_" + str(id) + "_gto"
        result = save_strategies_and_mapping(correct_files, dest_folder_name=folder)
        print(result)
