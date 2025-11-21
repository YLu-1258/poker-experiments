import json
import csv
from create_prompt import get_information, format_exploit_prompt_multi

data_source = "poker_experiment"
original_data_file = "data/data.csv"
verl_formatted_file = "data/data.jsonl"
hero = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

data = []
with open(original_data_file, 'r') as f:
    csv_reader = csv.DictReader(f)
    for row in csv_reader:
        game_id = int(row["game_id"])
        try:
            hand_dict = get_information(row, hero)
            if not hand_dict:
                print(f"Game {game_id}: No valid line for this hand.")
                continue

            prompt = format_exploit_prompt_multi(hand_dict)
            formatted = {
                "data_source" : data_source,
                "prompt" : [{
                    "role" : "user",
                    "content" : prompt
                }],
                "ability" : "poker",
                "reward_model" : {
                    "style" : "rule",
                    "ground_truth" : None
                },
                "extra_info" : {
                    "filler" : None
                }
            }
            if prompt:
                data.append(formatted)
        except:
            pass


# data = []
# for entry in dataset:
    # formatted = {
    #     "data_source" : data_source,
    #     "prompt" : [{
    #         "role" : "user",
    #         "content" : entry['context']
    #     }],
    #     "ability" : "math",
    #     "reward_model" : {
    #         "style" : "rule",
    #         "ground_truth" : entry['solution']
    #     },
    #     "extra_info" : {
    #         "target" : entry['target'],
    #         "numbers" : entry['numbers']
    #     }
    # }

#     data.append(formatted)
    
with open(verl_formatted_file, "w") as f:
    for entry in data:
        f.write(json.dumps(entry) + "\n")
