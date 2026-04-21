import json
import re
from collections import Counter
import matplotlib.pyplot as plt
import nltk
from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm
import os
from scipy.spatial.distance import cdist  # Added: for accelerated distance computation

# User-defined list of words to ignore (all lowercase)
ignore_words = [
    "to",
    "your",
    "the",
    "i",
    "a",
    "and",
    "is",
    "in",
    "of",
    "for",
    "on",
    "at",
    "it",
    "that",
    "this",
    "with",
    "as",
    "an",
    "be",
    "are",
    "by",
    "from",
    "or",
    "if",
    "not",
    "you",
    "we",
    "they",
    "he",
    "she",
    "my",
    "me",
    "all",
    "but",
    "so",
    "what",
    "when",
    "where",
    "who",
    "how",
    "intent",
    "oclock",
    "cyclist",
    "will",
    "am",
    "was",
    "safer",
    "do",
    "ensure",
    "given",
    "meters",
    "have",
    "has",
    "intended",
]

# Read jsonl files (combine multiple sources)
scenes = []
scene_objs_temp = []
scene_files = [
    "out/synthesized_scenes/basic_scenes/scenes_claude-sonnet-4-20250514.jsonl",
    "out/synthesized_scenes/basic_scenes/scenes_gpt-4.1.jsonl",
    "out/synthesized_scenes/basic_scenes/scenes_Qwen_Qwen3-235B-A22B-Instruct-2507.jsonl",
]
for file_path in scene_files:
    if not os.path.exists(file_path):
        continue
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            scenes.append(obj["emitter_scenario"])
            scene_objs_temp.append(obj)

print("length of scenes: ", len(scenes))

# Extract content inside single quotes
messages = []
scene_objs = []
for scene, obj in zip(scenes, scene_objs_temp):
    # Temporarily replace o'clock to avoid quote interference during extraction
    scene_temp = scene.replace("o'clock", "oclock").replace("o'clock", "oclock")

    # Remove 's and 's (case insensitive), as well as standalone ' and '
    scene_temp = re.sub(r"(['']s\b)", "", scene_temp, flags=re.IGNORECASE)
    # First look for content wrapped in single quotes (before removing all quotes)
    found = re.findall(r"'([^']+)'", scene_temp)
    # Remove remaining single quotes after extraction
    scene_temp = re.sub(r"[']", "", scene_temp)
    # If no single quote content found, try colon extraction
    if not found:
        idx = scene_temp.rfind(":")
        if idx != -1 and idx + 1 < len(scene_temp):
            possible_msg = scene_temp[idx + 1 :].strip()
            # Consider it a message as long as it's not too short
            if len(possible_msg) > 5:
                # Restore o'clock in the extracted message
                possible_msg = possible_msg.replace("oclock", "o'clock")
                messages.append(possible_msg)
                scene_objs.append(obj)
    else:
        # Restore o'clock in the extracted message
        extracted_msg = found[0].replace("oclock", "o'clock")
        messages.append(extracted_msg)
        scene_objs.append(obj)

print("Computing message embeddings ...")
model = SentenceTransformer("all-MiniLM-L6-v2")
message_embeddings = model.encode(messages, show_progress_bar=True)

# Deduplicate messages, keep the first occurrence of each sentence
unique_messages = []
unique_indices = []
seen = set()
for idx, msg in enumerate(messages):
    if msg not in seen:
        seen.add(msg)
        unique_messages.append(msg)
        unique_indices.append(idx)
# Process embeddings synchronously
unique_embeddings = message_embeddings[unique_indices]
unique_scene_objs = [scene_objs[i] for i in unique_indices]

print("length of unique_messages: ", len(unique_messages))

# 2. Farthest sampling implementation
sampling_ratio = 0.80  # Sampling ratio, adjustable
num_samples = int(len(messages) * sampling_ratio)
num_samples = min(num_samples, len(unique_messages))

# Optimized farthest sampling with pre-computed distance matrix
selected_indices = []
if len(unique_messages) > 0 and num_samples < len(unique_messages):
    import time

    start_time = time.time()

    # Pre-compute full distance matrix once
    print("Pre-computing distance matrix...")
    all_distances = cdist(unique_embeddings, unique_embeddings, metric="euclidean")
    print("Pre-computation done.")

    # Initialize with first point
    selected_indices.append(0)
    remaining_indices = set(range(1, len(unique_messages)))

    # Track minimum distance from each point to any selected point
    min_dists_to_selected = all_distances[0, :].copy()

    # Greedily select farthest points
    for _ in tqdm(range(1, num_samples)):
        # Find the point with maximum minimum distance to selected points
        farthest_idx = max(remaining_indices, key=lambda i: min_dists_to_selected[i])
        selected_indices.append(farthest_idx)
        remaining_indices.remove(farthest_idx)

        # Update minimum distances using the newly selected point
        new_dists = all_distances[farthest_idx, :]
        min_dists_to_selected = np.minimum(min_dists_to_selected, new_dists)

    end_time = time.time()
    print(
        f"Optimized farthest sampling completed in {end_time - start_time:.2f} seconds"
    )
else:
    selected_indices = list(range(len(unique_messages)))
    print("No sampling done.")


# Sampling results
sampled_messages = [unique_messages[i] for i in selected_indices]
selected_scenes = [unique_scene_objs[i] for i in selected_indices]
# for case in selected_scenes:
#     print(case['scene'])
# assert False

# # print unique_messages
# print("Unique messages: ", len(np.unique(sampled_messages)))
# print("Sampled messages: ", len(sampled_messages))
# print(sampled_messages)

# Overwrite to new file, preserve all original fields, reassign unique IDs
with open(
    "out/synthesized_scenes/selected_scenes/basic_scenes.jsonl",
    "w",
    encoding="utf-8",
) as f:
    for new_id, obj in enumerate(selected_scenes, start=1):
        # Re-assign unique ID
        obj["id"] = new_id
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

# Save sampled content to file
with open(
    "out/synthesized_scenes/selected_scenes/unique_message_sampled.txt",
    "w",
    encoding="utf-8",
) as f:
    for msg in sampled_messages:
        f.write(msg + "\n")

print(
    f"Farthest sampling done. Sampled {len(sampled_messages)} messages (ratio={sampling_ratio*100:.1f}%). Saved to scene_message_farthest_sampled.txt."
)

# All subsequent analysis is based on sampled_messages
# Tokenize and count word frequency (ignore case and ignore_words)
keywords = []
verbs = []  # Added: for storing verbs
for msg in sampled_messages:
    words = re.findall(r"\b[a-zA-Z]+\b", msg.lower())
    filtered_words = [w for w in words if w not in ignore_words]
    keywords.extend(filtered_words)
    # Use nltk for POS tagging, filter verbs
    tagged = nltk.pos_tag(filtered_words)
    verbs.extend([w for w, tag in tagged if tag.startswith("VB")])

counter = Counter(keywords)
verb_counter = Counter(verbs)  # Added: verb counting

# Get top 30 most common words
most_common = counter.most_common(30)
words, freqs = zip(*most_common) if most_common else ([], [])

# Plot word frequency distribution
plt.figure(figsize=(12, 6))
plt.bar(words, freqs, color="skyblue")
plt.xlabel("Word")
plt.ylabel("Frequency")
plt.title("Top 30 Most Frequent Words in eHMI Messages (Farthest Sampled)")
plt.xticks(rotation=45)
# Add percentage labels above bars
keywords_total = sum(counter.values())
for i, v in enumerate(freqs):
    percent = v / keywords_total * 100 if keywords_total else 0
    plt.text(
        i,
        v + max(freqs) * 0.01 if freqs else 0,
        f"{percent:.1f}%",
        ha="center",
        va="bottom",
        fontsize=10,
    )
plt.tight_layout()
plt.savefig("out/synthesized_scenes/selected_scenes/top30_word_distribution.png")
plt.show()

# Added: Plot verb frequency distribution
most_common_verbs = verb_counter.most_common(30)
if most_common_verbs:
    verb_words, verb_freqs = zip(*most_common_verbs)
    plt.figure(figsize=(12, 6))
    plt.bar(verb_words, verb_freqs, color="salmon")
    plt.xlabel("Verb")
    plt.ylabel("Frequency")
    plt.title("Top 30 Most Frequent Verbs in eHMI Messages (Farthest Sampled)")
    plt.xticks(rotation=45)
    # Add percentage labels above bars
    verbs_total = sum(verb_counter.values())
    for i, v in enumerate(verb_freqs):
        percent = v / verbs_total * 100 if verbs_total else 0
        plt.text(
            i,
            v + max(verb_freqs) * 0.01,
            f"{percent:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig("out/synthesized_scenes/selected_scenes/top30_verb_distribution.png")
    plt.show()

# Print statistics
print("Top 30 most frequent words:")
for k, v in most_common:
    print(f"{k}: {v}")

# Added: Print verb statistics
print("\nTop 30 most frequent verbs:")
for k, v in most_common_verbs:
    print(f"{k}: {v}")
