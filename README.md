\# Zombie Apocalypse Simulation: Agent-Based Model with Local LLM Narration



Project Overview



This project (hopefully) simulates a dynamic zombie apocalypse scenario using an Agent-Based Model (ABM). It leverages real-world geospatial data for map generation, implements behaviours for survivors and zombies, models environmental interactions, and integrates local Large Language Models (LLMs) via `llama.cpp` for emergent, horror-style narrative generation. The simulation progresses through time-scaled phases with evolving rules.



Goal: To create a flexible, scalable simulation engine capable of modelling outbreak dynamics in various real-world locations and generating a compelling narrative log alongside a cinematic video output.



---



Core Features



Dynamic Agent Behaviour:

&nbsp;    Zombies: Employ a KDTree-based chase logic targeting the nearest survivor. Features "dumb horde" vector movement and "smart" variants using road network pathfinding (`networkx`), activated via a mutation mechanic.

&nbsp;    Survivors: (Basic flee logic implemented - Full AI pending integration) Designed to incorporate fleeing, grouping, panicking, barricading, and betrayal behaviours based on proximity, group size, and stress levels.

&nbsp;Real-World Geospatial Data:

&nbsp;    Utilizes OpenStreetMap data via `osmnx` to automatically download and process buildings, rivers, and road networks for any specified `place\_name`.

&nbsp;    Uses a Coordinate Reference System (CRS) suitable for distance calculations (EPSG:3857 - Web Mercator).

&nbsp;Time-Scaled Simulation Phases: Agent speeds, bite radius, and mutation rates evolve across predefined simulation phases, representing different stages of the outbreak (e.g., 30min, 2hr, 1wk, 1mo).

&nbsp;Environmental Interaction: Rivers act as barriers; includes a fast, buffered check for zombie "drowning" events. (Zombie bridge concept prototyped but not implemented).

&nbsp;Mutations: Zombies randomly mutate into "smart" pathfinding variants based on phase-specific rates.

&nbsp;Decoupled Local LLM Narration:

&nbsp;    Simulation logs key statistics (`Tick`, `Phase`, `Counts`, `Stress`) to a CSV file (`apocalypse\_stats\_log.csv`).

&nbsp;    A separate script (`generate\_narrative.py`) reads the log and calls locally run LLMs (via `llama.cpp`) to generate narrative summaries after the simulation, avoiding performance bottlenecks. Supports model rotation (Llama-3, Mistral, Phi-3, Gemma).

&nbsp;Optimized Performance: Implements techniques like pathfinding throttling, vectorized river checks, and efficient agent spawning to improve simulation speed.

&nbsp;Cinematic Video Output: Renders simulation frames into an `.mp4` video file using `imageio`.



---



\## 🛠️ Setup \& Installation



Prerequisites:

&nbsp;\[Anaconda](https://www.anaconda.com/download) / Miniconda

&nbsp;\[Git](https://git-scm.com/downloads)

&nbsp;(Optional) C++ Compiler (e.g., MinGW via `m2w64-toolchain` in conda) for `llama.cpp`.



Steps:



1\.  Clone Repository:

&nbsp;   ```bash

&nbsp;   git clone \[https://github.com/YourUsername/zombie-apocalypse-sim.git](https://github.com/YourUsername/zombie-apocalypse-sim.git)

&nbsp;   cd zombie-apocalypse-sim

&nbsp;   ```



2\.  Create Environment:

&nbsp;   ```bash

&nbsp;   conda create -n zombie\_sim python=3.11 -y

&nbsp;   conda activate zombie\_sim

&nbsp;   ```



3. Install dependencies:

    ```bash
    conda install -c conda-forge geopandas osmnx matplotlib scipy networkx pandas -y
    pip install contextily "imageio[pyav]"
    ```

    `imageio[pyav]` writes the MP4 (the video step needs PyAV).

4. (Optional) Local LLMs for the narrative: build [llama.cpp](https://github.com/ggerganov/llama.cpp) and put some `.gguf` models in one folder. Without them the narrator falls back to a built-in template, so the pipeline still finishes.

---

## ▶️ Running the Simulation

Nothing machine-specific is hard-coded: every path is a flag or an environment variable, and outputs go to `./output` by default.

```bash
# a whole place (Overpass download; slow for a city)
python apocalypse.py --place "Cambridge, UK"

# a circle around a point: much faster
python apocalypse.py --point 52.2053,0.1218 --dist 1200 --population 3000

# fully offline, from a saved OpenStreetMap extract
curl -o town.osm "https://api.openstreetmap.org/api/0.6/map?bbox=0.1100,52.1990,0.1336,52.2116"
python apocalypse.py --osm-file town.osm --population 3000
```

This writes frames, the stats log (`apocalypse_stats_log.csv`) and the video (`ULTIMATE_APOCALYPSE_FAST.mp4`) into `--out`.

| Flag | Default | |
|---|---|---|
| `--out` | `output` (or `APOCALYPSE_OUT`) | output folder |
| `--frame-every` | `10` | ticks between frames |
| `--seed` | `42` | random seed (runs repeat exactly) |
| `--max-ticks` | none | stop after N ticks, keeping the phase order (150 ticks with 1,200 people runs in about a minute) |
| `--space` | none | Yggdrasil `space.json`, a path or URL (see below) |
| `--basemap` | off | CartoDB tiles. CARTO now asks for an API key and watermarks unkeyed tiles, so the map is drawn from the OSM layers instead |

If `overpass-api.de` is busy or blocked, set `OVERPASS_URL` to another Overpass instance, or use `--osm-file`.

### Space weather (Yggdrasil)

`--space` reads the `yggdrasil.space/1` digest from [yggdrasil-observatory](https://github.com/steve81uk/yggdrasil-observatory), for example its published `data/space.json`. The mapping is fiction, stated plainly: a geomagnetic storm takes the phone network down, so survivors get less warning.

- From Kp 4 to Kp 9, the flee distance shrinks from 100 m to 40 m and stress builds up to three times faster.
- An aurora over 10% tints the night map green.
- The Kp and storm level appear in every frame title.

### Narrative

```bash
python generate_narrative.py --out output --llama /path/to/llama-cli --models /path/to/gguf-folder
# or LLAMA_CPP / GGUF_DIR in the environment; with neither, the template narrator is used
```

This reads the stats log and writes `APOCALYPSE_NARRATIVE_LOG.txt`.

---

\## ⚡ Performance Notes \& Known Issues



&nbsp;Pathfinding Cost: While throttled, `nx.shortest\_path` for smart zombies remains computationally intensive. Increasing the `PATHFINDING\_INTERVAL` can improve speed at the cost of AI responsiveness.

&nbsp;Survivor AI Incomplete: The advanced 5-layer Survivor AI (grouping, panic, etc.) needs to be fully re-integrated from earlier prototypes for richer emergent behaviour.

&nbsp;Proxy Data: Uses approximate admin boundaries (`admin\_level: 10`) and random population sampling for broad compatibility. Replace with detailed building footprints and real Census/OA data (like our cached `cambridge\_populated\_OAs.geojson`) for higher fidelity in specific locations.

&nbsp;Memory Usage: Loading large geospatial files and generating many frames requires significant RAM. The video rendering step can also be memory-intensive.



---



\## 🔭 Future Development Ideas



&nbsp;Full Survivor AI: Integrate the complete 5-layer AI stack.

&nbsp;Advanced Pathfinding: Implement A directly or explore optimized routing libraries; consider obstacle avoidance (buildings).

&nbsp;Resource Management: Add supply locations and survivor needs (food, water).

&nbsp;Zombie Swarm Logic: Implement more complex horde behaviour beyond simple chase.

&nbsp;Interactive Dashboard: Build a Power BI or web-based (Dash/Streamlit) dashboard using the stats log.

&nbsp;Sound/Scent Model: Simulate sensory inputs for agent detection.

&nbsp;Save/Load State: Allow pausing and resuming long simulations.



---



\## ✨ Originality Note



This project synthesizes concepts from Agent-Based Modelling, geospatial analysis, and generative AI. While leveraging open-source libraries, the specific architecture, phased simulation rules, AI logic (especially the intended survivor stack), performance optimizations (like LLM decoupling and pathfinding throttling), and the integration pipeline for generating both video and narrative outputs represent original design and implementation work.

"# zombie-apocalypse-sim" 
