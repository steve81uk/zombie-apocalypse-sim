# generate_narrative.py - Reads log and calls LLM
import pandas as pd
import subprocess
import os
import time

# --- CONFIG ---
output_dir = r"C:\Users\steph\OneDrive\Documents"
data_log_file = os.path.join(output_dir, "apocalypse_stats_log.csv")
narrative_file = os.path.join(output_dir, "APOCALYPSE_NARRATIVE_LOG.txt")
llama_cpp_dir = r"C:\Users\steph\models\llama.cpp" # Directory containing main.exe
main_executable = os.path.join(llama_cpp_dir, "main.exe")

# --- LOCAL MODELS (Match your main script) ---
models = [
    {"name": "Llama-3-8B", "path": r"C:\Users\steph\models\llama-3-8b-instruct.Q4_K_M.gguf"},
    {"name": "Mistral-7B", "path": r"C:\Users\steph\models\mistral-7b-instruct-v0.2.Q4_K_M.gguf"},
    {"name": "Phi-3-mini", "path": r"C:\Users\steph\models\phi-3-mini-4k-instruct.Q4_K_M.gguf"},
    {"name": "Gemma-2B", "path": r"C:\Users\steph\models\gemma-2b-it.Q4_K_M.gguf"}
]

# --- LLM FUNCTION (Similar to before, but reads data) ---
def get_summary(tick, phase, infected, survivors, mutated, drowned, stress, model_idx):
    model = models[model_idx % len(models)]
    # More detailed prompt using all stats
    prompt = (
        f"Narrate a zombie apocalypse event in Cambridge, UK. It is Tick {tick}, during the '{phase}' phase. "
        f"There are {infected} infected and {survivors} survivors remaining. {mutated} zombies have mutated. "
        f"{drowned} have drowned. Average survivor stress is {stress:.0f}/100. "
        f"Write 2-4 evocative sentences in a dark, horror style, focusing on a specific detail or feeling."
    )
    cmd = [
        main_executable,
        "-m", model["path"],
        "-p", prompt,
        "-n", "100", # Max tokens for summary
        "--temp", "0.9", # Higher temp for more creativity
        "--top-k", "50",
        "--top-p", "0.9",
        "-c", "2048" # Context size
    ]
    print(f"  > Querying {model['name']} for Tick {tick}...")
    try:
        # Using shell=True might be needed on Windows if path issues persist, but less secure. Try without first.
        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='ignore', timeout=60) # Increased timeout
        
        # Clean the output - often includes the prompt itself
        output_lines = result.stdout.strip().split('\n')
        summary = ""
        found_prompt_end = False
        for line in output_lines:
             # Heuristic: Find where the repeated prompt ends and actual generation begins
             if prompt[-30:] in line: # Check if end of prompt is in line
                  found_prompt_end = True
                  continue # Skip lines that seem part of the prompt echo
             if found_prompt_end and line.strip(): # Take the first non-empty lines after prompt echo
                  summary += line.strip() + " "
                  if len(summary.split()) > 10: # Limit length roughly
                       break
        
        # Fallback if cleaning fails
        if not summary and result.stdout:
             summary = result.stdout.strip().split('\n')[-1] # Take last line as fallback
        elif not summary:
             summary = f"[SILENT_OR_ERROR] {model['name']} stderr: {result.stderr[:100]}"


        return summary.strip()

    except subprocess.TimeoutExpired:
        print(f"  >> Timeout error querying {model['name']}")
        return f"[TIMEOUT] {model['name']}"
    except FileNotFoundError:
        print(f"  >> ERROR: Cannot find llama.cpp executable at {main_executable}")
        return f"[EXECUTABLE_NOT_FOUND]"
    except Exception as e:
        print(f"  >> General error querying {model['name']}: {e}")
        return f"[ERROR] {model['name']}: {str(e)[:100]}"


# --- MAIN NARRATIVE GENERATION ---
print(f"Reading simulation log: {data_log_file}")
try:
    df_log = pd.read_csv(data_log_file)
except FileNotFoundError:
    print(f"ERROR: Log file not found at {data_log_file}. Run the simulation script first.")
    exit()

print(f"Found {len(df_log)} log entries.")
narrative = ["--- LOCAL LLM APOCALYPSE NARRATIVE ---\n"]
model_idx = 0
total_entries = len(df_log)

start_time = time.time()
for i, row in df_log.iterrows():
    # Only generate narrative for specific ticks (e.g., every N ticks or phase changes)
    # Let's do it every 50 ticks AND the last tick
    is_last_tick = (i == total_entries - 1)
    if row['Tick'] % 50 == 0 or is_last_tick:
        print(f"\nGenerating narrative for Tick {row['Tick']} ({i+1}/{total_entries})...")
        summary = get_summary(
            tick=int(row['Tick']),
            phase=row['Phase'],
            infected=int(row['Zombies']),
            survivors=int(row['Survivors']),
            mutated=int(row['Mutated']),
            drowned=int(row['Drowned']),
            stress=float(row['AvgStress']),
            model_idx=model_idx
        )
        narrative.append(f"[TICK {row['Tick']}] [{models[model_idx % len(models)]['name']}] {summary}")
        model_idx += 1 # Rotate model

# Add final summary if simulation ended early
if 'summary' not in locals() or not is_last_tick: # Check if last tick was already processed
     last_row = df_log.iloc[-1]
     final_summary = get_summary(
            tick=int(last_row['Tick']), phase="End State", infected=int(last_row['Zombies']),
            survivors=int(last_row['Survivors']), mutated=int(last_row['Mutated']),
            drowned=int(last_row['Drowned']), stress=float(last_row['AvgStress']), model_idx=model_idx
     )
     narrative.append(f"\n[FINAL STATE - TICK {last_row['Tick']}] [{models[model_idx % len(models)]['name']}] {final_summary}")


print(f"\nNarrative generation complete. Total time: {time.time() - start_time:.2f} seconds.")

# --- SAVE NARRATIVE ---
with open(narrative_file, 'w', encoding='utf-8') as f:
    f.write('\n'.join(narrative))

print(f"Narrative saved to: {narrative_file}")