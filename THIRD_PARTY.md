# Vendored source

- `uavrec/models/Patch_solver.py`: copied from `3D-Wind-Field-Prediction-Terrain/Patchsolver/models/Patch_solver.py`. Adjustments cover timm import compatibility, device placement, and an optional return_features path exposing the last block's hidden features in original node order. Default predictions, layer names and weight keys are preserved. The source header is retained. No standalone license file was present in the source checkout.
- `uavrec/wind/deeponet.py`: UAV-history encoder and one spatial residual. The branch/trunk product readout was informed by FLRONet's `TrunkNet` and `_BaseFLRONet.forward`; no FLRONet checkout is required at runtime.
- `uavrec/geowind2plan/rrt_path_search.py`: copied verbatim from `GeoWind2Plan-main/geowind2plan/rrt_path_search.py`; its MIT license is included alongside the module.
