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

# --- CONFIG ---
place_name = "Cambridge, UK"
population_sample = 15000 # Reduced for faster testing, increase later if needed
output_dir = r"C:\Users\steph\OneDrive\Documents"
frame_dir = os.path.join(output_dir, "ultimate_frames_fast")
os.makedirs(frame_dir, exist_ok=True)
video_file = os.path.join(output_dir, "ULTIMATE_APOCALYPSE_FAST.mp4")
# NEW: Data log file for narrative
data_log_file = os.path.join(output_dir, "apocalypse_stats_log.csv")

# --- SIMULATION PHASES (Time-Scaled) ---
phases = [
    {"name": "30min", "ticks": 30, "z_speed": 60, "s_speed": 0, "bite": 5, "mut_rate": 0.02},
    {"name": "2hr", "ticks": 60, "z_speed": 50, "s_speed": 20, "bite": 6, "mut_rate": 0.03},
    {"name": "12hr", "ticks": 120, "z_speed": 40, "s_speed": 35, "bite": 8, "mut_rate": 0.05},
    {"name": "1wk", "ticks": 200, "z_speed": 30, "s_speed": 50, "bite": 10, "mut_rate": 0.07},
    {"name": "1mo", "ticks": 300, "z_speed": 20, "s_speed": 60, "bite": 15, "mut_rate": 0.10},
]
# --- PATHFINDING THROTTLE ---
PATHFINDING_INTERVAL = 10 # Recalculate smart zombie path every 10 ticks

# --- LOAD WORLD ---
start_time = time.time()
print(f"Loading {place_name}...")
# Using buildings directly for spawning this time for more realism
gdf_buildings = ox.features_from_place(place_name, tags={'building': True}).to_crs(epsg=3857)
gdf_rivers = ox.features_from_place(place_name, tags={'waterway': 'river'}).to_crs(epsg=3857)
river_buffer = gdf_rivers.buffer(10).unary_union # Fast river check buffer

print("Building road network...")
G = ox.graph_from_place(place_name, network_type='walk')
# Project nodes before creating graph for consistency
nodes, edges = ox.graph_to_gdfs(G)
nodes = nodes.to_crs(epsg=3857)
edges = edges.to_crs(epsg=3857)
road_graph = ox.graph_from_gdfs(nodes, edges) # Use projected nodes/edges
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
                'barricaded': False, 'stress': 0, 'mutated': False, 'smart': False,
                'path': None, 'path_step': 0 # For pathfinding state
            })
            count += 1
        attempts += 1

agents_gdf = gpd.GeoDataFrame(agents, geometry='geom', crs='EPSG:3857')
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
        dumb_zombies = zombies[~zombies['smart']] # Include smart zombies whose path failed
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
                move = (vectors / norms) * phase['z_speed']
                new_z = z_coords_dumb + move
                agents_gdf.loc[dumb_zombies.index, 'geom'] = [Point(c) for c in new_z]
            elif z_coords_dumb.shape[0] > 0: # If there are zombies but targets fail (e.g. no survivors)
                 pass # Zombies stand still


        # --- SURVIVOR AI (RE-INTEGRATED - Placeholder, needs full logic) ---
        # Basic Flee for now - REPLACE with your full 5-layer logic later
        if not survivors.empty and not zombies.empty:
            z_coords_surv = np.array([p.coords[0] for p in zombies.geometry])
            z_tree_surv = KDTree(z_coords_surv)
            s_coords_surv = np.array([p.coords[0] for p in survivors.geometry])

            dist_to_z, nearest_z_idx = z_tree_surv.query(s_coords_surv, k=1)

            for i, surv_idx in enumerate(survivors.index):
                 if dist_to_z[i] < 100: # Flee Distance
                      s_pos = s_coords_surv[i]
                      flee_vector = s_pos - z_coords_surv[nearest_z_idx[i]]
                      norm = np.linalg.norm(flee_vector)
                      if norm > 0:
                           flee_vector = flee_vector / norm
                           new_pos = s_pos + flee_vector * phase['s_speed']
                           agents_gdf.at[surv_idx, 'geom'] = Point(new_pos)
                      agents_gdf.at[surv_idx, 'stress'] = min(100, agents_gdf.loc[surv_idx, 'stress'] + 1)
                 else:
                     agents_gdf.at[surv_idx, 'stress'] = max(0, agents_gdf.loc[surv_idx, 'stress'] - 0.5)
                     # Optional: Add wandering logic here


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
        avg_stress = survivors['stress'].mean() if len(survivors) > 0 else 0
        with open(data_log_file, 'a') as f:
            f.write(
                f"{tick},{phase['name']},{len(survivors)},{len(zombies)},"
                f"{len(zombies[zombies['mutated']])},{len(agents_gdf[agents_gdf['status'] == 'drowned'])},"
                f"{avg_stress:.2f}\n"
            )

        # --- FRAME SAVING (Reduced Frequency) ---
        if tick % 50 == 0: # Save frame every 50 ticks
            fig, ax = plt.subplots(figsize=(16,12))
            # Plotting layers
            gdf_buildings.plot(ax=ax, color='#404040', alpha=0.2, zorder=1) # Darker buildings
            gdf_rivers.plot(ax=ax, color='#003366', alpha=0.5, zorder=2) # Darker rivers
            edges.plot(ax=ax, color='#606060', linewidth=0.3, alpha=0.5, zorder=3) # Fainter roads

            # Use latest survivor/zombie dataframes
            survivors_plot = agents_gdf[agents_gdf['status'] == 'survivor']
            zombies_plot = agents_gdf[agents_gdf['status'] == 'zombie']
            smart_zombies_plot = zombies_plot[zombies_plot['smart']]
            dumb_zombies_plot = zombies_plot[~zombies_plot['smart']]

            survivors_plot.plot(ax=ax, color='yellow', markersize=0.5, zorder=5)
            smart_zombies_plot.plot(ax=ax, color='magenta', markersize=1.5, label='SMART ZOMBIES', zorder=6) # Magenta for visibility
            dumb_zombies_plot.plot(ax=ax, color='red', markersize=0.8, zorder=6)

            cx.add_basemap(ax, source=cx.providers.CartoDB.DarkMatter, zorder=0) # Dark basemap underneath
            ax.set_title(f"ULTIMATE FAST | {phase['name']} Tick {tick} | Infected: {len(zombies_plot)} | Mutated: {len(smart_zombies_plot)}", color='white')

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
    # Use imageio writer for better memory management with many frames
    with iio.imopen(video_file, 'w', plugin='ffmpeg') as writer:
         writer.init_video(codec='libx264', fps=10, pixel_format='yuv420p') # Adjust FPS as needed
         for filename in frame_files:
              frame = iio.imread(filename)
              writer.append_data(frame)
    print(f"Video rendering complete in {time.time() - render_start:.2f} seconds.")
    print(f"ULTIMATE APOCALYPSE (FAST) COMPLETE: {video_file}")
    print(f"Stats logged to: {data_log_file}")
except Exception as e:
     print(f"Error rendering video: {e}")
     print("Frames are still saved in:", frame_dir)


# --- SUGGESTION FOR NEXT STEP ---
print("\n--- NEXT STEP: NARRATIVE GENERATION ---")
print("Run the separate 'generate_narrative.py' script to create the story log.")