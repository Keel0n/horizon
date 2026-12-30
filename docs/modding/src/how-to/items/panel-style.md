# Choose an item panel style

On the client, `panel_style(mod_id, style)` chooses how the mod's `panel_items` panel looks.
It is a `WorldOnly` operation: call it through the client host while a world is open, not from
server code or a title-screen callback. The choice is kept for the session even while the panel
is hidden; it is not a saved player preference.

`PanelStyle` has three variants:

- `RecipeBook` (the default) uses recipe-book page arrows and a plain search field.
- `Viewer` uses square page buttons on a bar and the Recipes panel's search field. It changes
  drawing, not layout.
- `Classic { centred_search, window_width }` also changes layout: an 18 px ingredient grid sits
  2 px from the screen's right edge below an always-visible page row with wrapping navigation.
  The gap from the container window can exceed 2 px when the free width is not divisible by 18.
  The search field ends 4 px above the screen bottom by default. With `centred_search` and room
  under the window, it moves under the window and ends 2 px above the screen bottom instead.
  Nonempty searches with no matches are red; other Classic search text is white.

For Classic, `window_width: 0` uses the container's own bounds. A positive value reserves at least
that much width for a centred recipe window. This width option is Horizon's own, not a JEI 1.12
setting. The Classic wrench opens the owning mod's page in **Options > Mods**, not a shared
viewer configuration screen. Only the page arrows are tinted; the wrench retains its own colours.

Switching back to RecipeBook or Viewer restores the normal search text colour, including after
a failed Classic search. Changing the style does not replace the panel's item list or its event
handling.

## Recipe pages

`panel_recipes(mod_id, title, tabs, tab, views)` shows a page of recipes in the panel's place, under
`title` and a back button, with a row of `tabs` (each an item icon; `tab` is the selected one). The
game lays out each `RecipeView` with its own slots, arrow, flame, fluid wells and action button, and
pages the recipes to the panel's height. Build a view with `RecipeView::new(layout, slots, results)`,
then set `width` and `height` for a `Grid`, a `note` (a cooking time) or an `action` (a viewer's
"+": `Some(true)` enabled, `Some(false)` greyed). Each slot and result cycles through its stacks, one
a second. At most 4096 recipes and 64 tabs are shown; an empty list of views shows the items again.
Titles are cut to 256 bytes and notes to 1024 bytes, well units to 32 bytes and well tooltips to 32
lines and 8 KiB; sprite names over 256 bytes fall back to the plain tint, a stack with over 64 KiB
of components is left out of its cycle, and the whole page is bounded to 1,048,576 stacks and 64 MiB
of components plus tooltip payload.

The player's clicks come back as `panel_event`: `SlotClicked` (the recipe, the slot, results after
the slots, extra wells after the results, fluid inputs and outputs after the extra wells, and the
stack shown, `None` for a fluid well), `Action`, `Back`, `Tab` and `Page`. A key pressed while the
pointer is on a fluid well, plain or an extra well with a fluid icon, comes back as `KeyOverFluid`
with the key, recipe, slot, and fluid shown. Sending the same title and tab again keeps the page the
player turned to.
