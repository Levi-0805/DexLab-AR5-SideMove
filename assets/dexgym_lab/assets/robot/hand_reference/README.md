# Full-resolution factory B06 hands

The geometry comes from the user's desktop `hand` folder, specifically `zwhand_6dof_small_left_urdf.zip` (SHA-256 `c004c18ee8170e5ba803777e84e0588b29c770b0afe0a1b60929fea774f41c13`). It is not imported from a reduced simulation USD.

`source/meshes/` retains all 17 original factory STL files byte for byte. The supplier URDF and package XML retain model data and comments with whitespace normalized. `provenance.json` records the archive and original URDF hashes, each source mesh hash, each prepared link hash, and the face IDs of the complete removed factory collar.

The original palm mesh contains a separate circular mounting collar (2,434 triangles), surrounding the hand's 26 mm shaft. The supplied wrist adapter replaces that collar. `source/removed_factory_collar.stl` preserves the excluded component. Every other original triangle is retained without vertex movement or mesh reduction. Left finger STL files are copied unchanged; the right hand mirrors geometry and kinematics with the required axial-vector transformation.

The shaft axis is at factory-local X≈0, Y=1.019866 mm, and the exposed shaft spans Z=4…12 mm. The runtime mount centres it in the STEP flange's 26.1 mm bore with approximately 8 mm axial insertion. The transverse 3.1 mm hand bore runs along local X at Z=8.9 mm. Final left/right clock angles align it with the flange's 3.2 mm transverse holes at Z=21.9 mm and put both thumbs upward. This is a shaft/bore assembly with the original hand surfaces.

The hands retain 16 joints, six drive channels, ten approximate coupled followers and a normalized 430 g mass per side. `demo_target.json` and `mechanism_exclusions.json` retain the previously used DexLab reference control configuration; `REFERENCE_LICENSE` applies to that reference configuration. The factory mesh package has its own supplier provenance and does not declare a license in `source/package.xml`.

Rebuild using `python tools/import_supplier_hands.py --archive /path/to/zwhand_6dof_small_left_urdf.zip`, then rebuild the robot and convert its USD as described in the parent README.
