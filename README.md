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



3\.  Install Dependencies:

&nbsp;   ```bash

&nbsp;   conda install -c conda-forge geopandas osmnx matplotlib scipy imageio networkx pandas -y

&nbsp;   pip install contextily

&nbsp;   ```



4\.  (Optional) Setup Local LLMs:

&nbsp;    Create `models` directory: `mkdir models`

&nbsp;    Download GGUF models (e.g., from Hugging Face) into `models/`. See `generate\_narrative.py` for example paths.

&nbsp;    Clone and compile `llama.cpp`:

&nbsp;       ```bash

&nbsp;       git clone \[https://github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)

&nbsp;       cd llama.cpp

&nbsp;       make 

&nbsp;       cd .. 

&nbsp;       ```

&nbsp;    Ensure model paths and `llama.cpp` executable path in `generate\_narrative.py` are correct for your system.



---



\## ▶️ Running the Simulation



1\.  Activate environment: `conda activate zombie\_sim`

2\.  Run the main simulation engine:

&nbsp;   ```bash

&nbsp;   python Apocalypse.py 

&nbsp;   ```

&nbsp;    This generates frames, the stats log (`apocalypse\_stats\_log.csv`), and the video (`ULTIMATE\_APOCALYPSE\_FAST.mp4`).

3\.  Generate the narrative (Optional, Slow):

&nbsp;   ```bash

&nbsp;   python generate\_narrative.py

&nbsp;   ```

&nbsp;    This reads the stats log and calls the LLM to create `APOCALYPSE\_NARRATIVE\_LOG.txt`.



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
