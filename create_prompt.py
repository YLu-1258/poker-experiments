from range_parsing import get_opponent_response_triples
from typing import List, Tuple, Optional
from test_automation import parse_preflop_actions
import pandas as pd
# from training.utils import query_model
import json
import os
import re
from transformers import AutoTokenizer

import signal, time

class Timeout:
    def __init__(self, seconds):
        self.seconds = seconds
    def __enter__(self):
        signal.signal(signal.SIGALRM, self._raise_timeout)
        signal.alarm(self.seconds)
    def __exit__(self, exc_type, exc_value, traceback):
        signal.alarm(0)  # cancel any pending alarm
    def _raise_timeout(self, signum, frame):
        raise TimeoutError("Operation timed out")

def format_strategy(filename):
    # Load JSON file
    with open(filename, 'r') as f:
        data = json.load(f)
    
    # Remove unwanted keys
    cleaned_data = [
        {k: v for k, v in item.items() if k not in ('equity', 'ev')}
        for item in data
    ]
    
    return cleaned_data

def build_action_sequence(spot):
    preflop_order = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]
    postflop_order = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]

    def is_card(tok: str) -> bool:
        ranks = set("23456789TJQKA")
        suits = set("cdhs")
        return isinstance(tok, str) and len(tok) == 2 and tok[0] in ranks and tok[1] in suits

    out = []

    # === PREFLOP (rotate through seats; players who fold stop acting) ===
    folded = {pos: False for pos in preflop_order}
    i = 0  # index into preflop_order
    for act in spot["preflop_actions"]:
        # advance to next non-folded seat
        while folded[preflop_order[i]]:
            i = (i + 1) % len(preflop_order)
        pos = preflop_order[i]
        out.append(f"{pos}: {act}")
        if str(act).lower().startswith("fold"):
            folded[pos] = True
        i = (i + 1) % len(preflop_order)

    # === POSTFLOP (heads-up between hero and villain) ===
    hero = spot["hero_pos"]
    villain = spot["villain_pos"]

    # Determine who acts first postflop using seat order
    h_i, v_i = postflop_order.index(hero), postflop_order.index(villain)
    first, second = (hero, villain) if h_i < v_i else (villain, hero)
    heads = [first, second]

    # Flop label
    flop_cards = spot.get("flop_cards", "")
    out.append(f"Flop: {flop_cards}")

    # Iterate postflop sequence; reset actor at each street card
    actor_turn = 0  # 0 => first to act, 1 => second
    street = "flop"
    for tok in spot["postflop_sequence"]:
        if is_card(tok):
            if street == "flop":
                out.append(f"Turn: {tok}")
                street = "turn"
            elif street == "turn":
                out.append(f"River: {tok}")
                street = "river"
            actor_turn = 0  # new street: first to act goes again
        else:
            actor = heads[actor_turn % 2]
            out.append(f"{actor}: {tok}")
            actor_turn += 1

    return out

def get_information(row, hero) -> dict:
    #deepseek-ai/DeepSeek-R1-Distill-Llama-8B
    res = {"hero": hero, "game_id": int(row["game_id"])}
    preflop = parse_preflop_actions(row["preflop_actions"])
    # two_player_actions = [a for a in preflop if a != 'Fold']
    res["preflop_actions"] = preflop

    postflop_order = {
        "SB": 0,
        "BB": 1,
        "UTG": 2,
        "HJ": 3,
        "CO": 4,
        "BTN": 5,
    }

    # Determine which side this model is on in the row
    if row["model1"] == hero:
        my_pos, opp_pos = row["pos_1"], row["pos_2"]
        res["villain"] = row["model2"]
        res["hero_hand"] = row["cards_pos1"]
        res["villain_hand"] = row["cards_pos2"]
    elif row["model2"] == hero:
        my_pos, opp_pos = row["pos_2"], row["pos_1"]
        res["villain"] = row["model1"]
        res["hero_hand"] = row["cards_pos2"]
        res["villain_hand"] = row["cards_pos1"]
    else:
        raise ValueError(f"Model {hero} not found in this row.")
    
    res["flop_cards"] = row["flop_board"]
    res["turn_cards"] = row["turn_board"]
    res["river_cards"] = row["river_board"]

    res["hero_in_position"] = postflop_order[my_pos] > postflop_order[opp_pos]
    res["hero_pos"] = my_pos
    res["villain_pos"] = opp_pos

    res["hero_moves"] = []
    res["villain_ranges"] = []

    triples = get_opponent_response_triples(
        folder=f"/data/alexl/poker-experiments/training/game_{res['game_id']}_gto",
        hero_in_position=res["hero_in_position"],
        csv_path="/data/alexl/poker-experiments/data/data.csv"
    )

    if not triples:
        return False

    for seq, hero_action, villain_range in triples:
        villain_range = f"/data/alexl/poker-experiments/training/game_{res['game_id']}_gto/{villain_range}"
        res["postflop_sequence"] = seq
        res["hero_moves"].append(hero_action)
        res["villain_ranges"].append(villain_range)

    res["action_sequence"] = build_action_sequence(res)
    res["villain_stats"] = {"vpip": 455, "pfr": 181, "preflop_3bet": 0, "preflop_aggr": 174, "postflop_cbet": 16, "hands_played": 1000}
    #del res["preflop_actions"]
    #del res["postflop_sequence"]
    #del res["flop_cards"]

    return res

def format_exploit_prompt_multi(hand_dict: dict) -> str:
    """
    Build a paste-ready LLM prompt to modify GTO villain response ranges into exploitative ranges,
    supporting multiple alternative hero actions/nodes. The LLM must output one range per node,
    in the same order as hero_moves and villain_ranges.

    Assumptions (per specs):
      - Blinds: 1/2 (no antes)
      - Starting stacks: 200 chips each (100bb)
      - Postflop heads-up; BTN in position and acts last
      - hero_moves[i] is a river action label like 'Check' or 'Bet(9)' that defines node i
      - villain_ranges[i] is the GTO response range file for node i
      - action_sequence includes 'Flop:', 'Turn:', 'River:' markers
      - Output: for each node, SAME hands and action-count/order per hand; frequencies sum to 1.000; round(., 3)
    """
    hero = hand_dict.get("hero", "")
    villain = hand_dict.get("villain", "")
    hero_pos = hand_dict.get("hero_pos", "")
    villain_pos = hand_dict.get("villain_pos", "")
    hero_ip = hand_dict.get("hero_in_position", True)
    hero_hand = hand_dict.get("hero_hand", "")
    hero_moves = hand_dict.get("hero_moves", [])
    villain_ranges = hand_dict.get("villain_ranges", [])
    stats = hand_dict.get("villain_stats", {})
    seq = hand_dict.get("action_sequence", [])

    # ---- Parse streets & actions ----
    preflop_actions, flop_actions, turn_actions, river_actions = [], [], [], []
    flop_cards = ""
    turn_card = ""
    river_card = ""
    street = "Preflop"

    for item in seq:
        s = item.strip()
        if s.startswith("Flop:"):
            street = "Flop"
            flop_cards = s.split("Flop:", 1)[1].strip()
            continue
        if s.startswith("Turn:"):
            street = "Turn"
            turn_card = s.split("Turn:", 1)[1].strip()
            continue
        if s.startswith("River:"):
            street = "River"
            river_card = s.split("River:", 1)[1].strip()
            continue

        if street == "Preflop":
            preflop_actions.append(s)
        elif street == "Flop":
            flop_actions.append(s)
        elif street == "Turn":
            turn_actions.append(s)
        else:
            river_actions.append(s)

    # ---- Helpers ----
    def fmt_list(lines):
        return "\n".join(f"- {ln}" for ln in lines) if lines else "- (no actions recorded)"

    import re
    def extract_amount(text):
        m = re.search(r"Bet\((\d+)\)", text or "")
        return m.group(1) if m else None

    def pretty_ranges(data):
        if all(isinstance(sub, list) for sub in data):
            outer = []
            for sublist in data:
                inner = ",\n    ".join(
                    json.dumps(item, separators=(", ", ": ")) for item in sublist
                )
                outer.append(f"  [\n    {inner}\n  ]")
            return "[\n" + ",\n".join(outer) + "\n]"
        
        elif all(isinstance(sub, dict) for sub in data):
            inner = ",\n    ".join(
                json.dumps(item, separators=(", ", ": ")) for item in data
            )
            return "[\n    " + inner + "\n]"

    def example_range(n):
        if n == 2:
            return [
                {"hand": "Ac2c", "frequencies": ["0.998", "0.002"]},
                {"hand": "Ad2d", "frequencies": ["0.000", "1.000"]}
            ]
        elif n == 3:
            return [
                {"hand": "Ac2c", "frequencies": ["0.900", "0.050", "0.050"]},
                {"hand": "Ad2d", "frequencies": ["0.100", "0.200", "0.700"]}
            ]
        else:
            return [
                {"hand": "Ac2c", "frequencies": ["0.800", "0.100", "0.050", "0.050"]},
                {"hand": "Ad2d", "frequencies": ["0.050", "0.150", "0.300", "0.500"]}
            ]

    def example_range2(n):
        if n == 2:
            return [
                {"hand": "Kh9h", "frequencies": ["0.872", "0.128"]},
                {"hand": "Qh9h", "frequencies": ["0.310", "0.690"]}
            ]
        elif n == 3:
            return [
                {"hand": "Kh9h", "frequencies": ["0.150","0.250","0.600"]},
                {"hand": "Qh9h", "frequencies": ["0.300","0.400","0.300"]}
            ]
        else:
            return [
                {"hand": "7d7c", "frequencies": ["0.050","0.650","0.200","0.100"]},
                {"hand": "5h5s", "frequencies": ["0.100","0.700","0.150","0.050"]}
            ]

    def format_output_guideline(frequency_lengths):
        if len(frequency_lengths) == 1:
            data1, data2 = example_range(frequency_lengths[0]), example_range2(frequency_lengths[0])
        else:
            len1, len2 = frequency_lengths[0], frequency_lengths[1]
            data1, data2 = [example_range(len1), example_range(len2)], [example_range2(len1), example_range2(len2)]
        return '## Example A' + '\n' +pretty_ranges(data1) + '\n\n' + '## Example B' + '\n' + pretty_ranges(data2)

    def mapping_reminders(frequency_lengths):
        lines = []
        if 2 in frequency_lengths:
            lines.append("- The hand has 2 frequencies means: [check, bet].")
        if 3 in frequency_lengths:
            lines.append("- The hand has 3 frequencies means: [fold, check/call, raise].")
        if 4 in frequency_lengths:
            lines.append("- The hand has 4 frequencies means: [fold, check/call, raise, all in].")
        return "\n".join(lines)
                

    ip_text = "Hero is in position" if hero_ip else "Hero is out of position"

    # Stats (raw counts)
    hands_played = stats.get("hands_played", "")
    vpip = stats.get("vpip", "")
    pfr = stats.get("pfr", "")
    preflop_3bet = stats.get("preflop_3bet", "")
    preflop_aggr = stats.get("preflop_aggr", "")
    postflop_cbet = stats.get("postflop_cbet", "")

    # ---- Build common header ----
    header = f"""You are a specialist in 6-max No-Limit Texas Hold'em. Your task is to MODIFY one or more GTO response ranges (provided below) into EXPLOITATIVE response ranges for the Villain, based on Villain's long-run stats.

# Game settings
- Blinds: 1/2
- Starting stacks: 200 chips each (100bb)
- Postflop heads-up: Yes; {ip_text}

# Seats
- Villain (position: {villain_pos}): {villain}
- Hero (position: {hero_pos}): {hero}

# Board & hole cards
- Board: Flop [{flop_cards}], Turn [{turn_card}], River [{river_card}]
- Hero hand: [{hero_hand}]

# Action history
Preflop:
{fmt_list(preflop_actions)}

Flop:
{fmt_list(flop_actions)}

Turn:
{fmt_list(turn_actions)}

River:
{fmt_list(river_actions) + '\n' if hero_ip else ''}- Hero to move

# Villain long-run stats (raw counts over hands_played)
- hands_played: {hands_played}
- vpip: {vpip}
- pfr: {pfr}
- preflop_3bet: {preflop_3bet}
- preflop_aggr: {preflop_aggr}
- postflop_cbet: {postflop_cbet}
"""

    # ---- Build node sections ----
    if not hero_moves or not villain_ranges or len(hero_moves) != len(villain_ranges):
        # Fallback: handle as single node if mismatch
        hero_moves = hero_moves[:1]
        villain_ranges = villain_ranges[:1]

    node_sections = []
    frequency_lengths = []
    for i, (hm, vr) in enumerate(zip(hero_moves, villain_ranges), start=1):
        range_dict = format_strategy(vr)
        if not range_dict:
            return ""
        freqs = range_dict[0].get("frequencies")
        frequency_lengths.append(len(freqs))
        amt = extract_amount(hm)
        node_desc = f"Hero {hm.lower()}" if amt is None else f"Hero bets {amt} chips on the river ({hm})"
        section = f"""
# Node {i}: Villain GTO range in response to {node_desc}
{range_dict}

For Node {i}, modify ONLY the frequencies to produce an EXPLOITATIVE response range for Villain given the full line and stats.
- Keep the exact same set of "hand" strings and their order.
- Preserve, for each hand, the EXACT number of actions and their ORDER as in the input (2, 3, or 4). Do NOT add/remove actions; only change the frequency values.
- Frequencies for each hand MUST sum to exactly 1.000 after rounding.
- Round each frequency to 3 decimal places.
"""
        node_sections.append(section)

    # ---- Output rules (multi-node aware) ----
    n = len(node_sections)
    if n == 1:
        output_block = f"""# Output format (JSON only; no extra text)
Return a SINGLE range (a list of {{hand, frequencies}} objects), matching the input hands and per-hand action counts, with updated frequencies.

# Action-index mapping reminders
{mapping_reminders(frequency_lengths)}

# STRUCTURE EXAMPLES (FORMAT ONLY — DO NOT COPY VALUES)
Below are two **small-format examples** to show **how your JSON must be structured**.
- The real output will contain **many more hands and lines**; these are just shortened illustrations.
- Hands and frequencies below are **placeholders** — do **not** copy or reuse them.
- Always keep the same hands, order, and per-hand action counts from the input.

{format_output_guideline(frequency_lengths)}

Now generate the EXPLOITATIVE response range for the current input above.
Return **only** the JSON in the required format (no text, no markdown).
"""
    else:
        output_block = f"""# Output format (JSON only; no extra text)
Return a LIST with **{n} items**, one per node, **in the SAME ORDER as the nodes above**.
- Item i is the reweighted range for Node i.
- Each item is itself a list of objects: [{{"hand": "...","frequencies":[...]}}, ...]
- Do NOT include any labels or extra keys; just the outer list of ranges.

# Action-index mapping reminders
{mapping_reminders(frequency_lengths)}

# STRUCTURE EXAMPLES (FORMAT ONLY — DO NOT COPY VALUES)
Below are two **small-format examples** to show **how your JSON must be structured**.
- The real output will contain **many more hands and lines**; these are just shortened illustrations.
- Hands and frequencies below are **placeholders** — do **not** copy or reuse them.
- Always keep the same hands, order, and per-hand action counts from the input.

{format_output_guideline(frequency_lengths)}

Now generate the EXPLOITATIVE response ranges for the current input above.
Return **only** the JSON in the required format (no text, no markdown).
"""

    prompt = (
        header
        + "\n".join(node_sections)
        + "\n"
        + output_block
    )
    return prompt



CACHE_FILE = "/data/alexl/poker-experiments/training/inference_cache/range_generation.json"
def load_cache():
    """Load cache from file if it exists."""
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r") as f:
            return json.load(f)
    return {}

def save_cache(cache):
    """Write cache back to file."""
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)

def extract_json(output: str):
    # This regex captures everything between ```json and ```
    match = re.search(r"```json\s*(.*)", output, re.DOTALL)
    if match:
        json_str = match.group(1).strip()
        # Optionally trim trailing ``` if it happens to exist
        json_str = re.sub(r"```.*$", "", json_str, flags=re.DOTALL).strip()

        return json.loads(json_str)
    raise ValueError("No JSON block found in output.")


#folder = "training/finalData/gto_data/game_7_gto"
# print(get_opponent_response_triples(folder, hero_in_position=True,  csv_path="data.csv"))   # IP
# print(get_opponent_response_triples(folder, hero_in_position=False, csv_path="data.csv"))  # OOP


def run_inference(start, end):
    df = pd.read_csv('data/data.csv')
    cache = load_cache()
    model = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    tokenizer = AutoTokenizer.from_pretrained(model)

    for idx in range(start, end):
        row = df.loc[idx]
        game_id = int(row["game_id"])
        try:
            with Timeout(500):
                info = get_information(row, "deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
                if not info:
                    print(f"Game {game_id}: No valid line for this hand.")
                else:
                    print(info)
                    prompt = format_exploit_prompt_multi(info)
                    print(prompt)
                    if not prompt:
                        continue
                    if prompt in cache:
                        response = cache[prompt]["response"]
                    else:
                        num_tokens = len(tokenizer.encode(prompt))
                        # print(f"Game {game_id}: Prompt has {num_tokens} tokens.")
                        if num_tokens > 16000:
                            print(f"Game {game_id}: Prompt too long ({num_tokens} tokens).")
                            continue
                        response = query_model(prompt, model, 6000)
                        if "</think>" in response:
                            response = response.split("</think>")[-1]
                        cache[prompt] = {
                            "game_id": game_id,
                            "response": response,
                        }
                        save_cache(cache)

                    print(response)
        except TimeoutError:
            print(f"timeout on game {game_id}, skipping")
            continue

def range_is_valid(range_data: dict) -> bool:
    expected = len(range_data[0].get("frequencies", []))
    for item in range_data:
        freqs = item.get("frequencies")
        if not isinstance(freqs, list) or len(freqs) != expected:
            return False
    return True

def main():
    cache = load_cache()
    parsed_results = {}
    successful_parsed, unsuccessful_parsed = 0, 0
    # print(cache.values())
    for entry in cache.values():
        response = entry.get("response")
        if not response:
            continue
        game_id = entry.get("game_id")
        try:
            parsed = extract_json(response)
            successful_parsed += 1
            if (len(parsed) == 2 and all(isinstance(x, list) for x in parsed)):
                parsed_results[game_id] = {
                    "checking_range": parsed[0],
                    "betting_range": parsed[1]
                }
            else:
                parsed_results[game_id] = {
                    "checking_range": parsed,
                    "betting_range": parsed
                }

        

        except Exception as e:
            print(f"Failed to parse response for game {game_id}: {e}")
            print(response)
            # if game_id == 64: print(response)
            unsuccessful_parsed += 1

    # with open("training/finalData/new_prompt_exploitative_ranges.json", "w") as f:
    #     json.dump(parsed_results, f, indent=2)
    print(f"Successfully parsed: {successful_parsed}, Unsuccessful: {unsuccessful_parsed}")

if __name__ == "__main__":
    # main()
    # run_inference(161, 545)
    df = pd.read_csv('data/data.csv')
    model = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

    row = df.loc[32]
    game_id = int(row["game_id"])


    info = get_information(row, "deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    if not info:
        print(f"Game {game_id}: No valid line for this hand.")
    else:
        prompt = format_exploit_prompt_multi(info)
        print(prompt)
    # print(game_id)

    
    

# model = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
# response = query_model(prompt, model, 6000)
# print(response)
# print(format_strategy("gto_data/game_9_gto/strategy_39.json"))