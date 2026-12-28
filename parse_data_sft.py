import json
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(filename='parse.log', encoding='utf-8', level=logging.DEBUG)

Data_List = []

with open("/data/geometry-ai-train/dataset/sft_train.jsonl","r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            row = json.loads(line)
            Data_List.append(row)

# logger.debug("Data:%s", Data_List)
# This works I confirm.

# We have a list of json lines now.

def process_into_type(data_set_line: dict) -> dict:

    return {
        "prompt": [{"role": "user", "content": data_set_line["messages"][0]["content"]}],
        "completion": [{"role": "assistant", "content": data_set_line["messages"][1]["content"]}]
    }

dataset = map(process_into_type, Data_List)
dataset = list(dataset)

# logger.debug("After Process:%s", next(iter(dataset)))
# logger.debug("After Process:%s", dataset)
# This works too.
