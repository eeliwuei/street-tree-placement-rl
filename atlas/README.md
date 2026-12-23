# Atlas of the held-out blocks

A static page (`index.html`, `atlas.css`, `atlas.js`) and its data (`data/`). Serve the folder with any web server.

`data/blocks/<block>.json` holds building outlines and heights, canopy, the frontage zone (ground 2–6 m from buildings), and for each tree size five
designs: TreePlanter greedy, frontage greedy, the learned policy, the best tier-1 rule for the block mean and the building-side
rule. The files are written by `build_data.py` from the output of `../experiments/ped/atlas_export.py`.

## Data licence

The page code follows the licence of the repository. The files in `data/blocks/` do not. They are derived from the layers
listed in `../docs/DATA.md`, among them Overture Maps and OpenStreetMap (ODbL 1.0, attribution and share-alike) and
GlobalBuildingAtlas (CC BY-NC 4.0, non-commercial). Use them only under those terms, with attribution, and not commercially.
The coastline in `data/land.json` is from Natural Earth (public domain). Streets in the page are loaded from OpenFreeMap
(OpenMapTiles, OpenStreetMap contributors).

The outlines and heights are model inputs and contain errors. The positions are not planting advice.
