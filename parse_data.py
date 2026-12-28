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
