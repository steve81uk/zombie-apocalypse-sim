# ultimate_apocalypse_v_FAST.py - OPTIMIZED ENGINE
import geopandas as gpd
import osmnx as ox
import numpy as np
import matplotlib.pyplot as plt
import contextily as cx
from scipy.spatial import KDTree
from shapely.geometry import Point
import random
import os
import imageio.v3 as iio
import networkx as nx
import pandas as pd
import time # To measure performance
import argparse
import json

# --- CONFIG (command line; every default works on any machine) ---
ap = argparse.ArgumentParser(description="Agent-based zombie outbreak on real OpenStreetMap streets.")
ap.add_argument("--place", default="Cambridge, UK", help="place name for OpenStreetMap (whole area)")
ap.add_argument("--point", help="lat,lon: simulate a circle around this point instead of a whole place (much faster)")
ap.add_argument("--dist", type=int, default=1500, help="radius in metres for --point")
ap.add_argument("--osm-file", help="read a saved .osm extract instead of querying Overpass, e.g. from "
                "https://api.openstreetmap.org/api/0.6/map?bbox=minlon,minlat,maxlon,maxlat")
ap.add_argument("--population", type=int, default=15000)
ap.add_argument("--out", default=os.environ.get("APOCALYPSE_OUT", "output"), help="output folder (or APOCALYPSE_OUT)")
ap.add_argument("--frame-every", type=int, default=10, help="save a frame every N ticks")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--max-ticks", type=int, help="stop after this many ticks (the phases are cut short, in order)")
ap.add_argument("--space", help="Yggdrasil space.json (path or URL): real space weather shapes the outbreak")
ap.add_argument("--basemap", action="store_true", help="add CartoDB DarkMatter tiles (CARTO now asks for an API "
                "key, so unkeyed tiles come back watermarked; off by default, the OSM layers are drawn instead)")
args = ap.parse_args()
if os.environ.get("OVERPASS_URL"):
    ox.settings.overpass_url = os.environ["OVERPASS_URL"]
random.seed(args.seed)
np.random.seed(args.seed)

place_name = args.place
population_sample = args.population
output_dir = args.out
frame_dir = os.path.join(output_dir, "ultimate_frames_fast")
os.makedirs(frame_dir, exist_ok=True)
video_file = os.path.join(output_dir, "ULTIMATE_APOCALYPSE_FAST.mp4")
# NEW: Data log file for narrative
data_log_file = os.path.join(output_dir, "apocalypse_stats_log.csv")

# --- SPACE WEATHER (optional, from Yggdrasil's yggdrasil.space/1 digest) ---
# A fictional mapping, stated plainly: a geomagnetic storm takes the phone network down, so survivors
# get less warning (shorter flee distance) and panic more; an aurora overhead tints the night sky.
sky = {"kp": None, "storm": "G0", "aurora": 0, "flee": 100, "stress": 1.0, "label": ""}
if args.space:
    try:
        if args.space.startswith("http"):
            import urllib.request
            space = json.load(urllib.request.urlopen(args.space, timeout=30))
        else:
            space = json.load(open(args.space))
        assert space.get("schema") == "yggdrasil.space/1", "not a yggdrasil.space/1 document"
        kp = space["kp"].get("nowcast") if space["kp"].get("nowcast") is not None else space["kp"]["now"]
        sky.update(kp=kp, storm=space["kp"]["storm"], aurora=(space.get("aurora") or {}).get("max_pct") or 0)
        blackout = min(1.0, max(0.0, (kp - 4) / 5))          # Kp 4 -> none, Kp 9 -> total
        sky["flee"] = 100 * (1 - 0.6 * blackout)
        sky["stress"] = 1 + 2 * blackout
        sky["label"] = f" | Kp {kp:.1f} {sky['storm']}" + (" | COMMS DOWN" if blackout > 0.3 else "")
        print(f"Space weather: Kp {kp:.1f} ({sky['storm']}), flee distance {sky['flee']:.0f} m")
    except Exception as e:
        print(f"Space weather unavailable ({type(e).__name__}: {e}); running a quiet sky.")

# --- SIMULATION PHASES (Time-Scaled) ---
phases = [
    {"name": "30min", "ticks": 30, "z_speed": 60, "s_speed": 0, "bite": 5, "mut_rate": 0.02},
    {"name": "2hr", "ticks": 60, "z_speed": 50, "s_speed": 20, "bite": 6, "mut_rate": 0.03},
    {"name": "12hr", "ticks": 120, "z_speed": 40, "s_speed": 35, "bite": 8, "mut_rate": 0.05},
    {"name": "1wk", "ticks": 200, "z_speed": 30, "s_speed": 50, "bite": 10, "mut_rate": 0.07},
    {"name": "1mo", "ticks": 300, "z_speed": 20, "s_speed": 60, "bite": 15, "mut_rate": 0.10},
]
if args.max_ticks:                       # keep the phase order, trim the tail: a short run is the outbreak's start
    left, kept = args.max_ticks, []
    for ph in phases:
        if left <= 0:
            break
        kept.append({**ph, "ticks": min(ph["ticks"], left)})
        left -= kept[-1]["ticks"]
    phases = kept
# --- PATHFINDING THROTTLE ---
PATHFINDING_INTERVAL = 10 # Recalculate smart zombie path every 10 ticks

# --- LOAD WORLD ---
start_time = time.time()
print("Loading the map...")
# Using buildings directly for spawning this time for more realism
if args.osm_file:
    place_name = os.path.basename(args.osm_file)
    features = lambda tags: ox.features_from_xml(args.osm_file, tags=tags)
    G = ox.graph_from_xml(args.osm_file, retain_all=False)
    G = ox.truncate.largest_component(G, strongly=False)
elif args.point:
    lat, lon = (float(v) for v in args.point.split(","))
    place_name = f"{lat:.4f},{lon:.4f} r{args.dist}m"
    features = lambda tags: ox.features_from_point((lat, lon), tags=tags, dist=args.dist)
    G = ox.graph_from_point((lat, lon), dist=args.dist, network_type='walk')
else:
    features = lambda tags: ox.features_from_place(place_name, tags=tags)
    G = ox.graph_from_place(place_name, network_type='walk')
# keep polygons only: building nodes/lines cannot contain spawn points
gdf_buildings = features({'building': True}).to_crs(epsg=3857)
gdf_buildings = gdf_buildings[gdf_buildings.geom_type.isin(["Polygon", "MultiPolygon"])]
try:
    gdf_rivers = features({'waterway': 'river'}).to_crs(epsg=3857)
except Exception:  # osmnx raises when an area has no matching features
    gdf_rivers = gpd.GeoDataFrame(geometry=[], crs="EPSG:3857")
river_buffer = gdf_rivers.buffer(10).union_all() if len(gdf_rivers) else Point(0, 0).buffer(0)  # fast river check

print("Building road network...")
# Project the GRAPH, not only its GeoDataFrames: to_crs() moves the geometry column but leaves each
# node's x/y in degrees, so nearest_nodes() and path-following ran in the wrong units and sent smart
# zombies towards (0, 52) in Web Mercator, i.e. off the map.
road_graph = ox.project_graph(G, to_crs="EPSG:3857")
nodes, edges = ox.graph_to_gdfs(road_graph)
print(f"World loaded in {time.time() - start_time:.2f} seconds.")

# --- SPAWN AGENTS ---
print("Spawning survivors...")
spawn_start = time.time()
agents = []
# Use only a fraction of buildings for spawning to speed up if needed
building_sample = gdf_buildings.sample(frac=0.5, random_state=42) # Sample 50%
agents_per_building = max(1, population_sample // len(building_sample))

for _, row in building_sample.iterrows():
    poly = row.geometry
    # More efficient point generation within polygon (if polygon is simple)
    minx, miny, maxx, maxy = poly.bounds
    count = 0
    attempts = 0
    while count < agents_per_building and attempts < agents_per_building * 5: # Limit attempts
        pt = Point(random.uniform(minx, maxx), random.uniform(miny, maxy))
        if poly.contains(pt):
            agents.append({
                'geom': pt, 'status': 'survivor', 'group_id': None, 'panic': False,
                'barricaded': False, 'stress': 0.0, 'mutated': False, 'smart': False,
                'path': None, 'path_step': 0 # For pathfinding state
            })
            count += 1
        attempts += 1

agents_gdf = gpd.GeoDataFrame(agents, geometry='geom', crs='EPSG:3857')
# frame the town, not every road that leaves it: the buildings' extent plus a margin
bx0, by0, bx1, by1 = gdf_buildings.total_bounds
pad = 0.04 * max(bx1 - bx0, by1 - by0)
view = (bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
if not agents_gdf.empty:
    agents_gdf.at[random.randint(0, len(agents_gdf)-1), 'status'] = 'zombie'
else:
    print("Warning: No agents spawned!")
    exit()

print(f"Spawned {len(agents_gdf)} agents in {time.time() - spawn_start:.2f} seconds.")

# --- SETUP DATA LOG ---
with open(data_log_file, 'w') as f:
    f.write("Tick,Phase,Survivors,Zombies,Mutated,Drowned,AvgStress\n")

# --- SIMULATION ---
frame_files = []
tick = 0
total_ticks = sum(p['ticks'] for p in phases)
sim_start_time = time.time()

for phase_idx, phase in enumerate(phases):
    print(f"\n--- PHASE: {phase['name']} (Ticks {tick+1}-{tick + phase['ticks']}) ---")
    for t in range(phase['ticks']):
        tick_start_time = time.time()
        tick += 1
        
        zombies = agents_gdf[agents_gdf['status'] == 'zombie']
        survivors = agents_gdf[agents_gdf['status'] == 'survivor']

        if len(survivors) == 0:
            print("ALL INFECTED.")
            break # Break inner loop
        if len(zombies) == 0:
             print("ALL ZOMBIES ELIMINATED.")
             break # Break inner loop

        # --- B: ZOMBIE MUTATIONS ---
        if random.random() < phase['mut_rate'] and len(zombies)>0 :
            mut_z_candidates = zombies[~zombies['mutated']] # Only mutate non-mutated
            if not mut_z_candidates.empty:
                mut_z = mut_z_candidates.sample(1)
                idx = mut_z.index[0]
                agents_gdf.at[idx, 'mutated'] = True
                agents_gdf.at[idx, 'smart'] = True
                print(f"🧟 MUTATION! Zombie {idx} evolved at tick {tick}.")

        # --- C: SMART ZOMBIE PATHFINDING (THROTTLED) ---
        agents_gdf.loc[zombies.index, 'smart'] = zombies['mutated']   # mutated zombies retry pathfinding
        zombies = agents_gdf[agents_gdf['status'] == 'zombie']
        smart_zombies = zombies[zombies['smart']]
        if not smart_zombies.empty and not survivors.empty:
            s_coords = np.array([p.coords[0] for p in survivors.geometry])
            s_tree = KDTree(s_coords)

            for idx in smart_zombies.index:
                # Only calculate a new path every N ticks or if no path exists
                if tick % PATHFINDING_INTERVAL == 0 or agents_gdf.loc[idx, 'path'] is None:
                    try:
                        z_pos = agents_gdf.loc[idx, 'geom'].coords[0]
                        # Find closest survivor overall
                        dist, target_s_idx_in_tree = s_tree.query(z_pos, k=1)
                        target_s_pos = s_coords[target_s_idx_in_tree]
                        
                        # Find nearest road nodes
                        orig_node = ox.distance.nearest_nodes(road_graph, z_pos[0], z_pos[1])
                        target_node = ox.distance.nearest_nodes(road_graph, target_s_pos[0], target_s_pos[1])

                        if orig_node != target_node:
                            path = nx.shortest_path(road_graph, orig_node, target_node, weight='length')
                            agents_gdf.at[idx, 'path'] = path
                            agents_gdf.at[idx, 'path_step'] = 0 # Start at beginning of path
                        else: # Already at target node or target is very close
                             agents_gdf.at[idx, 'path'] = None 
                             agents_gdf.at[idx, 'path_step'] = 0

                    except (nx.NetworkXNoPath, nx.NodeNotFound, IndexError, ValueError):
                        # Handle cases where pathfinding fails (e.g., disconnected graph, KDTree empty)
                        agents_gdf.at[idx, 'path'] = None
                        agents_gdf.at[idx, 'path_step'] = 0

                # Move along the existing path
                current_path = agents_gdf.loc[idx, 'path']
                if current_path and len(current_path) > agents_gdf.loc[idx, 'path_step'] + 1:
                    step = agents_gdf.loc[idx, 'path_step']
                    next_node_id = current_path[step + 1]
                    next_node = road_graph.nodes[next_node_id]
                    
                    current_pos = np.array(agents_gdf.loc[idx, 'geom'].coords[0])
                    target_pos = np.array([next_node['x'], next_node['y']])
                    vector = target_pos - current_pos
                    distance_to_node = np.linalg.norm(vector)
                    
                    if distance_to_node > 0:
                        move_dist = min(phase['z_speed'], distance_to_node) # Don't overshoot node
                        move_vector = vector / distance_to_node * move_dist
                        new_pos = current_pos + move_vector
                        agents_gdf.at[idx, 'geom'] = Point(new_pos)

                        # If close enough to node, advance path step
                        if np.linalg.norm(new_pos - target_pos) < 5: # Threshold distance to node
                             agents_gdf.at[idx, 'path_step'] += 1
                    else: # Already at the node, advance path step
                         agents_gdf.at[idx, 'path_step'] += 1

                else: # No path or finished path, fall back to dumb movement
                     agents_gdf.at[idx, 'smart'] = False # Temporarily act dumb if path fails/ends
                     agents_gdf.at[idx, 'path'] = None


        # --- DUMB ZOMBIE CHASE (Vector Movement) ---
        # re-read the flags: a smart zombie whose path ended this tick (it reached the road node nearest
        # its target, usually outside the building the survivor is in) chases directly for the last metres
        dumb_zombies = agents_gdf[(agents_gdf['status'] == 'zombie') & ~agents_gdf['smart'].astype(bool)]
        if not dumb_zombies.empty and not survivors.empty:
            s_coords_dumb = np.array([p.coords[0] for p in survivors.geometry])
            s_tree_dumb = KDTree(s_coords_dumb)
            z_coords_dumb = np.array([p.coords[0] for p in dumb_zombies.geometry])
            
            distances, targets = s_tree_dumb.query(z_coords_dumb, k=1)
            # Ensure targets is always 1D array even if only one zombie
            if z_coords_dumb.shape[0] == 1:
                 targets = np.array([targets])

            if targets.size > 0 and np.max(targets) < len(s_coords_dumb): # Check valid indices
                t_coords = s_coords_dumb[targets]
                vectors = t_coords - z_coords_dumb
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                # Prevent division by zero if zombie is exactly on survivor
                norms[norms == 0] = 1e-6 # small number instead of 1
                # step at most the distance to the target: a full-speed step overshot the survivor (60 m
                # past a 5 m bite radius), so zombies orbited their prey and the outbreak never spread
                move = (vectors / norms) * np.minimum(phase['z_speed'], norms)
                # a few metres of shamble: zombies that share a spot (a fresh victim and its biter) drift
                # apart and pick different prey, instead of moving as one pack with one bite per tick
                new_z = z_coords_dumb + move + np.random.normal(0, 4, move.shape)
                agents_gdf.loc[dumb_zombies.index, 'geom'] = [Point(c) for c in new_z]
            elif z_coords_dumb.shape[0] > 0: # If there are zombies but targets fail (e.g. no survivors)
                 pass # Zombies stand still


        # --- INFECTION ---
        # Rebuild zombie tree AFTER movement
        zombies_after_move = agents_gdf[agents_gdf['status'] == 'zombie']
        survivors_after_move = agents_gdf[agents_gdf['status'] == 'survivor']

        if not zombies_after_move.empty and not survivors_after_move.empty:
            z_coords_infect = np.array([p.coords[0] for p in zombies_after_move.geometry])
            z_tree_infect = KDTree(z_coords_infect)
            s_coords_infect = np.array([p.coords[0] for p in survivors_after_move.geometry])
            
            # Find survivors within bite radius
            bitten_indices_in_survivor_array = z_tree_infect.query_ball_point(s_coords_infect, r=phase['bite'])
            
            actual_bitten_indices = []
            for i, nearby_z_indices in enumerate(bitten_indices_in_survivor_array):
                if len(nearby_z_indices) > 0:
                    # Check barricaded status if you add it back
                    # if not agents_gdf.loc[survivors_after_move.index[i], 'barricaded']:
                    actual_bitten_indices.append(survivors_after_move.index[i])
            
            if actual_bitten_indices:
                agents_gdf.loc[actual_bitten_indices, 'status'] = 'zombie'
                #print(f"Tick {tick}: {len(actual_bitten_indices)} bitten.") # Reduce print frequency

        # --- SURVIVOR AI (RE-INTEGRATED - Placeholder, needs full logic) ---
        # Basic Flee for now - REPLACE with your full 5-layer logic later
        # resolved after the bites, against where the zombies are NOW: before, survivors fled from the
        # zombies' old positions and the bite check came after the flee, so a zombie that had caught its
        # target always found it exactly s_speed metres away again (a permanent 20 m stand-off)
        zombies = agents_gdf[agents_gdf['status'] == 'zombie']
        survivors = agents_gdf[agents_gdf['status'] == 'survivor']
        if not survivors.empty and not zombies.empty:
            z_coords_surv = np.array([p.coords[0] for p in zombies.geometry])
            z_tree_surv = KDTree(z_coords_surv)
            s_coords_surv = np.array([p.coords[0] for p in survivors.geometry])

            dist_to_z, nearest_z_idx = z_tree_surv.query(s_coords_surv, k=1)

            for i, surv_idx in enumerate(survivors.index):
                 if dist_to_z[i] < sky['flee']: # Flee distance (shorter when a storm cuts the phones)
                      s_pos = s_coords_surv[i]
                      flee_vector = s_pos - z_coords_surv[nearest_z_idx[i]]
                      norm = np.linalg.norm(flee_vector)
                      if norm > 0:
                           flee_vector = flee_vector / norm
                           new_pos = s_pos + flee_vector * phase['s_speed']
                           agents_gdf.at[surv_idx, 'geom'] = Point(new_pos)
                      agents_gdf.at[surv_idx, 'stress'] = min(100, agents_gdf.loc[surv_idx, 'stress'] + sky['stress'])
                 else:
                     agents_gdf.at[surv_idx, 'stress'] = max(0, agents_gdf.loc[surv_idx, 'stress'] - 0.5)
                     # Optional: Add wandering logic here


        # --- RIVER DROWNING (Using fast buffer check) ---
        # Check geometry directly, it's faster than iterating
        try:
             in_river_mask = agents_gdf.geometry.within(river_buffer)
             potential_drowners = agents_gdf[in_river_mask & (agents_gdf['status'] == 'zombie')]
             if not potential_drowners.empty:
                  # Apply random chance vectorized
                  drown_mask = np.random.rand(len(potential_drowners)) < 0.7 # RIVER_DROWN_CHANCE
                  drowned_indices = potential_drowners[drown_mask].index
                  if not drowned_indices.empty:
                       agents_gdf.loc[drowned_indices, 'status'] = 'drowned'
                       # print(f"🌊 {len(drowned_indices)} zombies drowned.") # Reduce print frequency
        except Exception as e:
             print(f"Error during river check: {e}") # Debugging

        # --- DATA LOGGING (For external narrative generation) ---
        # counted after bites and drownings, so each row is the state at the end of the tick
        survivors = agents_gdf[agents_gdf['status'] == 'survivor']
        zombies = agents_gdf[agents_gdf['status'] == 'zombie']
        avg_stress = survivors['stress'].mean() if len(survivors) > 0 else 0
        with open(data_log_file, 'a') as f:
            f.write(
                f"{tick},{phase['name']},{len(survivors)},{len(zombies)},"
                f"{len(zombies[zombies['mutated']])},{len(agents_gdf[agents_gdf['status'] == 'drowned'])},"
                f"{avg_stress:.2f}\n"
            )

        # --- FRAME SAVING (Reduced Frequency) ---
        if tick % args.frame_every == 0 or len(survivors) == 0 or len(zombies) == 0:
            fig, ax = plt.subplots(figsize=(16,12))
            # Plotting layers
            ax.set_facecolor('#05070a')
            gdf_buildings.plot(ax=ax, color='#1d2633', edgecolor='#2b3a4d', linewidth=0.2, zorder=1)
            if len(gdf_rivers):
                gdf_rivers.plot(ax=ax, color='#1f5fa8', linewidth=2.5, alpha=0.8, zorder=2)
            edges.plot(ax=ax, color='#3a4656', linewidth=0.4, alpha=0.8, zorder=3)
            ax.set_xlim(view[0], view[2]); ax.set_ylim(view[1], view[3])

            # Use latest survivor/zombie dataframes
            survivors_plot = agents_gdf[agents_gdf['status'] == 'survivor']
            zombies_plot = agents_gdf[agents_gdf['status'] == 'zombie']
            smart_zombies_plot = zombies_plot[zombies_plot['mutated']]
            dumb_zombies_plot = zombies_plot[~zombies_plot['mutated']]

            if sky['aurora'] >= 10:  # aurora overhead: a green veil over the night map
                ax.axhspan(*ax.get_ylim(), color='#39ff88', alpha=min(0.18, sky['aurora'] / 400), zorder=4)
            survivors_plot.plot(ax=ax, color='yellow', markersize=0.5, zorder=5)
            smart_zombies_plot.plot(ax=ax, color='magenta', markersize=1.5, label='SMART ZOMBIES', zorder=6) # Magenta for visibility
            dumb_zombies_plot.plot(ax=ax, color='red', markersize=0.8, zorder=6)

            if args.basemap:
                try:
                    cx.add_basemap(ax, source=cx.providers.CartoDB.DarkMatter, zorder=0) # Dark basemap underneath
                except Exception as e:
                    print(f"Basemap unavailable ({type(e).__name__}); plain background.")
                    args.basemap = False
            ax.set_title(f"ULTIMATE FAST | {phase['name']} Tick {tick} | Infected: {len(zombies_plot)} | Mutated: {len(smart_zombies_plot)}{sky['label']}", color='white')

            # Minimal axes for cleaner look
            ax.set_xticks([])
            ax.set_yticks([])

            f = os.path.join(frame_dir, f"ult_fast_{tick:04d}.png")
            plt.savefig(f, dpi=90, facecolor='black', bbox_inches='tight') # Lower DPI, tight bbox
            plt.close(fig) # Explicitly close figure
            frame_files.append(f)
            print(f"Saved frame {len(frame_files)} at tick {tick}. Time: {time.time() - tick_start_time:.2f}s")


    if len(survivors) == 0 or len(zombies) == 0:
        break # Break outer loop

# --- FINAL VIDEO ---
print(f"\nSimulation complete after {tick} ticks. Total time: {time.time() - sim_start_time:.2f} seconds.")
print("Rendering final video...")
render_start = time.time()
try:
    # imageio v3 + PyAV (pip install "imageio[pyav]"). The old v2-style init_video/append_data calls
    # do not exist on a v3 writer, so the video step always failed and only frames were left.
    frames = [iio.imread(f)[..., :3] for f in frame_files]
    h = min(fr.shape[0] for fr in frames) // 2 * 2   # bbox_inches='tight' varies sizes; libx264 needs even
    w = min(fr.shape[1] for fr in frames) // 2 * 2
    with iio.imopen(video_file, 'w', plugin='pyav') as writer:
         writer.init_video_stream('libx264', fps=10)
         for frame in frames:
              writer.write_frame(np.ascontiguousarray(frame[:h, :w]))
    print(f"Video rendering complete in {time.time() - render_start:.2f} seconds.")
    print(f"ULTIMATE APOCALYPSE (FAST) COMPLETE: {video_file}")
    print(f"Stats logged to: {data_log_file}")
except Exception as e:
     print(f"Error rendering video: {e}")
     print("Frames are still saved in:", frame_dir)


# --- SUGGESTION FOR NEXT STEP ---
print("\n--- NEXT STEP: NARRATIVE GENERATION ---")
print("Run the separate 'generate_narrative.py' script to create the story log.")