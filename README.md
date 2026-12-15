# #17000 far-terrain proof frames

In-game far-terrain frames for #17000, before and after the change in
`crates/horizon-client-render/src/lod.rs`.

- **before**: base `1b53178911` (the merge base; old reduction).
- **after**: head `13e3c8d9fd` (branch `fix-17000-lod-sparse-canopy`).

World: seed `4815162342`, creative, offscreen 1280x720, `lodDistance:384`,
`farDetail:full`, render distance 32, time 6000 (noon). The player stands on a
single block at `y-1` so they hold the issue's viewpoint (feet at `y`, eye at
`y+1.62`) without falling while far terrain streams. Both runs read the same
generated world save; the only difference between the two binaries is the
reduction in `lod.rs`.

- `far-230-before.png`, `far-230-after.png` - `/tp @s 230 190 1000 10 20`, far
  terrain over the cherry grove (~550 blocks off).
- `far-311-before.png`, `far-311-after.png` - `/tp @s 311 125 603 9 -4`, the
  same grove ~950 blocks off.
- `loaded-212-before.png`, `loaded-212-after.png` - `/tp @s 212 190 1110 10 20`,
  the grove in loaded chunks (control).
- `compare-230.png`, `compare-311.png` - stacked before (top) / after (bottom)
  crops of the same region of the frame.

Binaries: before `horizon-client.exe` 181130240 B SHA-256
`287D60399C469EAB...`; after 181166080 B SHA-256 `6C5798423B2A55A5...`.

Built with `cargo build --locked --profile fast -p horizon-game -p horizon-client-lib
-p horizon-server -p horizon-official -p horizon-relay --bin horizon-client --bin horizon-ctl`.

Frames were taken while the outer tiles of the 384-chunk far ring were still
streaming: the grove at 550-950 blocks is at the near edge of the detail ring
(tiles of 4-block cells, `levels[0]` in `horizon-ctl status`), which refines
first.
