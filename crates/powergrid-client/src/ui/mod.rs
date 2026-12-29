mod determine_order;
mod event_log;
pub(crate) mod helpers;
pub(crate) use helpers::is_active_player;
mod left_panel;
mod lobby;
mod local_setup;
mod login;
mod main_menu;
mod overlays;
mod phases;
mod plant_market;
mod register;
mod room_browser;

use egui::{Color32, RichText};
use phases::{
    auction_panel, build_cities_panel, bureaucracy_panel, buy_resources_panel, discard_plant_panel,
    discard_resource_panel, power_cities_fuel_panel,
};
use powergrid_bot_strategy::{
    default_registry,
    features::{evaluate_plant, PlantValuation},
    BotProfile,
};
use powergrid_core::types::{Phase, PlayerColor, PlayerId};

use crate::{
    local::LocalConfig,
    state::{AppState, BottomTab, Screen},
    theme,
    ws::WsChannels,
};

/// Side-effects requested by the UI for the app to apply after the egui pass.
pub enum UiAction {
    None,
    StartLocal(LocalConfig),
    ExitToMenu,
    Exit,
    ToggleFullscreen,
}

// ---------------------------------------------------------------------------
// Main UI function (called from eframe App::update each frame)
// ---------------------------------------------------------------------------

pub fn ui_system(
    root: &mut egui::Ui,
    state: &mut AppState,
    channels: Option<&WsChannels>,
) -> UiAction {
    let ctx = &root.ctx().clone();
    theme::apply(ctx);

    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.menu_open = !state.menu_open;
    }

    if matches!(state.screen, Screen::Game)
        && !ctx.egui_wants_keyboard_input()
        && ctx.input(|i| i.key_pressed(egui::Key::Space))
    {
        state.bottom_panel_open = !state.bottom_panel_open;
    }

    // Bot valuation popup — local play only ("local" is the fixed room name
    // start_local_session uses; see local.rs).
    if matches!(state.screen, Screen::Game)
        && state.current_room.as_deref() == Some("local")
        && !ctx.egui_wants_keyboard_input()
        && ctx.input(|i| i.key_pressed(egui::Key::B))
    {
        state.valuation_open = !state.valuation_open;
    }

    let mut action = UiAction::None;

    match state.screen {
        Screen::MainMenu => {
            main_menu::main_menu_screen(root, state, &mut action);
        }
        Screen::LocalSetup => {
            local_setup::local_setup_screen(root, state, &mut action);
        }
        Screen::Login => {
            login::login_screen(root, state);
        }
        Screen::Register => {
            register::register_screen(root, state);
        }
        Screen::RoomBrowser => {
            room_browser::room_browser_screen(root, state, channels);
        }
        Screen::Game => {
            game_screen(root, state, channels);
        }
    }

    // Version/protocol overlay (bottom-right) on every screen except active
    // gameplay — i.e. shown in menus, login, room browser, and the in-room
    // lobby, but hidden once a game is actually in progress to keep the board
    // uncluttered.
    let in_active_game = matches!(state.screen, Screen::Game)
        && state
            .game_state
            .as_ref()
            .is_some_and(|gs| !matches!(gs.phase, Phase::Lobby));
    if !in_active_game {
        version_overlay(ctx, state);
    }

    if state.menu_open {
        egui::Window::new("MENU")
            .collapsible(false)
            .resizable(false)
            .movable(false)
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                ui.add_space(8.0);
                if ui
                    .add(helpers::neon_button(
                        "[ BACK TO MAIN MENU ]",
                        theme::NEON_AMBER,
                    ))
                    .clicked()
                {
                    state.connected = false;
                    state.pending_connect = false;
                    state.my_id = None;
                    state.current_room = None;
                    state.game_state = None;
                    state.map = None;
                    state.error_message = None;
                    state.screen = Screen::MainMenu;
                    state.menu_open = false;
                    action = UiAction::ExitToMenu;
                }
                ui.add_space(4.0);
                let fs_label = if state.fullscreen {
                    "[ WINDOWED MODE ]"
                } else {
                    "[ FULLSCREEN ]"
                };
                if ui
                    .add(helpers::neon_button(fs_label, theme::NEON_CYAN))
                    .clicked()
                {
                    state.fullscreen = !state.fullscreen;
                    state.menu_open = false;
                    action = UiAction::ToggleFullscreen;
                }
                ui.add_space(4.0);
                if ui
                    .add(helpers::neon_button("[ EXIT ]", theme::NEON_RED))
                    .clicked()
                {
                    action = UiAction::Exit;
                }
                ui.add_space(4.0);
            });
    }

    action
}

// ---------------------------------------------------------------------------
// Version overlay
// ---------------------------------------------------------------------------

/// Small dim readout in the bottom-right corner: the client's own version and
/// protocol, plus the server's once connected. If the server's protocol differs
/// from ours it's drawn in red as a mismatch warning.
fn version_overlay(ctx: &egui::Context, state: &AppState) {
    let client_proto = powergrid_core::PROTOCOL_VERSION;
    let dim = egui::Color32::from_gray(120);

    egui::Area::new(egui::Id::unique("version_overlay"))
        .order(egui::Order::Foreground)
        .interactable(false)
        .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-8.0, -6.0))
        .show(ctx, |ui| {
            ui.with_layout(egui::Layout::top_down(egui::Align::Max), |ui| {
                ui.label(
                    RichText::new(format!(
                        "CLIENT v{} · protocol {}",
                        env!("CARGO_PKG_VERSION"),
                        client_proto
                    ))
                    .color(dim)
                    .size(11.0),
                );

                if state.connected {
                    let ver = state.server_version.as_deref().unwrap_or("?");
                    let proto = state
                        .server_protocol
                        .map(|p| p.to_string())
                        .unwrap_or_else(|| "?".to_string());
                    let mismatch = matches!(state.server_protocol, Some(p) if p != client_proto);
                    let color = if mismatch { theme::NEON_RED } else { dim };
                    ui.label(
                        RichText::new(format!("SERVER v{ver} · protocol {proto}"))
                            .color(color)
                            .size(11.0),
                    );
                }
            });
        });
}

// ---------------------------------------------------------------------------
// Game screen
// ---------------------------------------------------------------------------

fn game_screen(root: &mut egui::Ui, state: &mut AppState, channels: Option<&WsChannels>) {
    let ctx = &root.ctx().clone();
    let Some(gs) = state.game_state.clone() else {
        egui::CentralPanel::default().show(root, |ui| {
            ui.centered_and_justified(|ui| {
                ui.label(
                    RichText::new("● AWAITING UPLINK…")
                        .color(theme::NEON_AMBER)
                        .heading(),
                );
            });
        });
        return;
    };

    let my_id = state.my_id.unwrap_or_default();

    if matches!(gs.phase, Phase::Lobby) {
        lobby::lobby_screen(root, state, channels, &gs, my_id);
        return;
    }

    // GameOver overlay — rendered last so it floats above everything
    if let Phase::GameOver { .. } = gs.phase {
        phases::game_over_overlay(ctx, &gs);
    }

    // Left panel: floating overlay sized to fit the player count, vertically centered.
    let content_w = compute_left_panel_width(ctx, &gs);
    let panel_natural_h = compute_left_panel_height(ctx, &gs);
    let screen_h = ctx.content_rect().height();
    let needs_scroll = panel_natural_h > screen_h - 16.0;
    let panel_outer_h = if needs_scroll {
        screen_h - 16.0
    } else {
        panel_natural_h
    };
    let y_top = ((screen_h - panel_outer_h) / 2.0).max(8.0);

    // right edge = area x (8) + frame inner margin left (8) + content + frame inner margin right (8)
    state.left_panel_width = 8.0 + 16.0 + content_w;

    egui::Area::new(egui::Id::unique("player_panel"))
        .fixed_pos(egui::pos2(8.0, y_top))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            theme::neon_frame().show(ui, |ui| {
                ui.set_width(content_w);
                if needs_scroll {
                    egui::ScrollArea::vertical()
                        .max_height(panel_outer_h - 16.0)
                        .show(ui, |ui| {
                            ui.add_space(6.0);
                            left_panel::left_panel_contents(ui, &gs, my_id);
                        });
                } else {
                    ui.add_space(6.0);
                    left_panel::left_panel_contents(ui, &gs, my_id);
                }
            });
        });

    egui::CentralPanel::default()
        .frame(
            egui::Frame::NONE
                .fill(theme::BG_MAP)
                .inner_margin(egui::Margin::same(0)),
        )
        .show(root, |ui| {
            crate::map_panel::draw(ui, state, &gs, my_id);
        });

    // ── Floating overlays (rendered over the map) ─────────────────────────────
    // DETERMINE ORDER — top-left corner
    determine_order::determine_order_overlay(ctx, &gs);
    // Plant/auction market — top-right corner; captures its rect so the
    // auction action panel and info panel can anchor below it.
    plant_market::plant_market_overlay(ctx, state, channels, &gs, my_id);
    // Resource market — bottom-right corner. Renders before the cart so
    // `resource_market_width` is fresh this frame.
    overlays::resource_market_overlay(ctx, state, &gs, my_id);

    floating_action_panel(ctx, state, channels, &gs, my_id);

    // ── Bot valuation popup ("b" toggles, local play only) ────────────────────
    if state.current_room.as_deref() == Some("local") {
        valuation_window(ctx, state, &gs, my_id);
    }

    // ── Buy-resources cart (anchored directly left of the market) ─────────────
    buy_cart_panel(ctx, state, channels, &gs, my_id);

    // ── Info panel toggle + panel (Space or button, drops down from the
    // ── top panel) ─────────────────────────────────────────────────────────
    if state.bottom_panel_open {
        bottom_info_panel(ctx, state, &gs);
    } else {
        info_panel_toggle(ctx, state);
    }
}

/// `[ ▼ INFO ]` toggle for `bottom_info_panel`, drawn directly under the
/// plant market overlay on the right (mirrors `floating_action_panel`'s use of
/// `state.plant_market_bottom`/`FLOAT_GAP`). Opens the panel, which then drops
/// down from this same corner.
fn info_panel_toggle(ctx: &egui::Context, state: &mut AppState) {
    let x = ctx.content_rect().right() - CORNER_MARGIN;
    let y = state.plant_market_bottom + FLOAT_GAP;

    egui::Area::new(egui::Id::unique("info_panel_toggle"))
        .fixed_pos(egui::pos2(x, y))
        .pivot(egui::Align2::RIGHT_TOP)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            if ui
                .add(helpers::neon_button("[ ▼ INFO ]", theme::NEON_CYAN))
                .clicked()
            {
                state.bottom_panel_open = true;
            }
        });
}

// ---------------------------------------------------------------------------
// Bot valuation popup ("b" key, local play only)
// ---------------------------------------------------------------------------

/// Live Elektro valuation table — one row per market plant, one column per
/// bot — showing exactly what `evaluate_plant` (LOGIC.md's
/// `MaximumBid = PlantValue` model) thinks each plant is worth to each bot
/// right now. **Local play only**: the wire protocol never reveals which seats
/// are bots or what difficulty they run, so bot identity has to be derived
/// from the deterministic color→difficulty mapping `start_local_session`
/// builds (see local.rs: `all_colors` minus the human's color, in order,
/// zipped with `local_bots`) — a mapping only the local client can reproduce.
fn valuation_window(
    ctx: &egui::Context,
    state: &mut AppState,
    gs: &powergrid_core::GameStateView,
    my_id: PlayerId,
) {
    if !state.valuation_open {
        // Small affordance tab visible when the popup is closed.
        egui::Area::new(egui::Id::unique("valuation_toggle_area"))
            .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(8.0, -8.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                if ui
                    .add(helpers::neon_button("[ b: VALUATIONS ]", theme::NEON_GREEN))
                    .clicked()
                {
                    state.valuation_open = true;
                }
            });
        return;
    }

    let Some(map) = state.map.clone() else {
        return;
    };

    // Reproduce start_local_session's color assignment: all six colors, minus
    // whichever one the human took, in order — index i is "Bot {i+1}", whose
    // configured difficulty lives at `local_bots[i]`.
    let human_color = gs.player(my_id).map(|p| p.color);
    const ALL_COLORS: [PlayerColor; 6] = [
        PlayerColor::Red,
        PlayerColor::Blue,
        PlayerColor::Green,
        PlayerColor::Yellow,
        PlayerColor::Purple,
        PlayerColor::White,
    ];
    let bot_colors: Vec<PlayerColor> = ALL_COLORS
        .iter()
        .copied()
        .filter(|&c| Some(c) != human_color)
        .collect();

    // Reconstruct the full GameState — evaluate_plant needs map/graph access
    // that the wire-safe GameStateView doesn't carry directly.
    let gstate = gs.clone().into_game_state(&map);
    let registry = default_registry();

    let bots: Vec<(&powergrid_core::types::Player, &BotProfile)> = gstate
        .players
        .iter()
        .filter(|p| p.id != my_id)
        .filter_map(|p| {
            let idx = bot_colors.iter().position(|&c| c == p.color)?;
            let difficulty = *state.local_bots.get(idx)?;
            Some((p, registry.profile_for(difficulty)))
        })
        .collect();

    if bots.is_empty() {
        return;
    }

    const COL_W: f32 = 150.0;
    let panel_w = 110.0 + bots.len() as f32 * COL_W;

    egui::Window::new("BOT VALUATIONS")
        .resizable(false)
        .collapsible(false)
        .order(egui::Order::Foreground)
        .frame(theme::panel_frame(6))
        .default_width(panel_w)
        .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(8.0, -8.0))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("ELEKTRO VALUE  —  MaxBid = PlantValue (LOGIC.md)")
                        .color(theme::NEON_GREEN)
                        .monospace()
                        .small(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(helpers::neon_button("[ b: close ]", theme::NEON_GREEN))
                        .clicked()
                    {
                        state.valuation_open = false;
                    }
                });
            });
            ui.separator();

            egui::ScrollArea::vertical()
                .max_height(360.0)
                .show(ui, |ui| {
                    // Header row: a blank plant-column gutter + one column per bot
                    // (color dot + bot name + difficulty).
                    ui.horizontal(|ui| {
                        ui.add_space(80.0);
                        for (player, profile) in &bots {
                            ui.scope(|ui| {
                                ui.set_width(COL_W);
                                ui.horizontal(|ui| {
                                    let (rect, _) = ui.allocate_exact_size(
                                        egui::vec2(8.0, 8.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().circle_filled(
                                        rect.center(),
                                        4.0,
                                        crate::state::player_color_to_egui(player.color),
                                    );
                                    ui.label(
                                        RichText::new(format!(
                                            "{} ({})",
                                            player.name, profile.display_name
                                        ))
                                        .color(theme::TEXT_BRIGHT)
                                        .monospace()
                                        .small(),
                                    );
                                });
                            });
                        }
                    });
                    ui.separator();

                    // One row per plant currently up for auction.
                    for plant in &gstate.market.actual {
                        ui.horizontal(|ui| {
                            ui.scope(|ui| {
                                ui.set_width(76.0);
                                ui.label(
                                    RichText::new(format!(
                                        "#{:<3}{:>2}c ${}",
                                        plant.number, plant.cities, plant.cost
                                    ))
                                    .color(theme::TEXT_MID)
                                    .monospace()
                                    .small(),
                                );
                            });

                            for (player, profile) in &bots {
                                let valuation =
                                    evaluate_plant(plant, player, &gstate, &profile.auction);
                                let color = if valuation.total >= profile.auction.min_open_score {
                                    theme::NEON_GREEN
                                } else {
                                    theme::TEXT_DIM
                                };
                                let resp = ui.add_sized(
                                    egui::vec2(COL_W, ui.spacing().interact_size.y),
                                    egui::Label::new(
                                        RichText::new(format!("{:>5.0}", valuation.total))
                                            .color(color)
                                            .monospace(),
                                    ),
                                );
                                resp.on_hover_ui(|ui| valuation_breakdown(ui, &valuation));
                            }
                        });
                    }
                });
        });
}

/// Component breakdown for a single plant valuation — shown on cell hover.
/// Mirrors the seven signed terms of `PlantValuation` plus the floored total
/// (LOGIC.md's `PlantValue ≈ IncomeGain + FuelSavings + EndgameBonus +
/// DenialBonus − OperatingCost − FuelRisk − ReplacementWaste`).
fn valuation_breakdown(ui: &mut egui::Ui, v: &PlantValuation) {
    ui.set_width(230.0);
    let row = |ui: &mut egui::Ui, label: &str, value: f32, color: Color32| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(label)
                    .color(theme::TEXT_DIM)
                    .monospace()
                    .small(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{value:>+7.1}"))
                        .color(color)
                        .monospace()
                        .small(),
                );
            });
        });
    };
    row(
        ui,
        "Incremental income",
        v.incremental_income,
        theme::NEON_CYAN,
    );
    row(ui, "Fuel savings", v.fuel_savings, theme::NEON_CYAN);
    row(ui, "Capacity premium", v.capacity_premium, theme::NEON_CYAN);
    row(ui, "Denial bonus", v.denial, theme::NEON_CYAN);
    row(ui, "Operating cost", -v.operating_cost, theme::NEON_RED);
    row(ui, "Fuel risk", -v.fuel_risk, theme::NEON_RED);
    row(
        ui,
        "Replacement waste",
        -v.replacement_waste,
        theme::NEON_RED,
    );
    ui.separator();
    row(ui, "TOTAL = Max Bid", v.total, theme::NEON_GREEN);
}

// ---------------------------------------------------------------------------
// Bottom-right tabbed info panel
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Left-panel dynamic width
// ---------------------------------------------------------------------------

fn compute_left_panel_width(ctx: &egui::Context, gs: &powergrid_core::GameStateView) -> f32 {
    const MIN_W: f32 = 200.0;
    const MAX_W: f32 = 320.0;
    // Overhead: card inner margin (6*2=12) + frame stroke (~2) + scrollbar (~16) + extra padding (~14)
    const OVERHEAD: f32 = 44.0;

    let style = ctx.global_style();
    // Approximate monospace char width as 0.6 × font size (accurate for typical monospace fonts).
    let mono_char_w = style
        .text_styles
        .get(&egui::TextStyle::Monospace)
        .map(|f| f.size)
        .unwrap_or(12.0)
        * 0.6;
    let small_char_w = style
        .text_styles
        .get(&egui::TextStyle::Small)
        .map(|f| f.size)
        .unwrap_or(10.0)
        * 0.6;

    let measure = |text: &str, char_w: f32| -> f32 { text.chars().count() as f32 * char_w };

    let mut max_content = 0f32;

    for pid in &gs.player_order {
        if let Some(p) = gs.player(*pid) {
            let capacity: u32 = p.plants.iter().map(|pl| pl.cities as u32).sum();
            let header = format!("{} (you)", p.name);
            let capacity_line = format!(
                "capacity {} / cities {}",
                capacity,
                gs.player_city_count(p.id)
            );
            let has_plants = !p.plants.is_empty();
            let res_w = left_panel::resource_col_width(&p.resources);
            let has_res = res_w > 0.0;
            let row_w = match (has_plants, has_res) {
                (true, true) => crate::card_painter::CARD_W + left_panel::PLANT_RES_GAP + res_w,
                (true, false) => crate::card_painter::CARD_W,
                (false, true) => res_w,
                (false, false) => 0.0,
            };
            // House icon (ICON wide) + item_spacing.x (6) precedes the name in the header row.
            let icon_w = left_panel::ICON + 6.0;
            max_content = max_content
                .max(row_w)
                .max(icon_w + measure(&header, mono_char_w))
                .max(measure(&capacity_line, small_char_w));
        }
    }

    (max_content + OVERHEAD).clamp(MIN_W, MAX_W)
}

/// Estimated outer frame height for the player panel, reading cached card heights.
/// On the first frame before any card has been measured, falls back to DEFAULT_H per card.
/// The outer height includes the neon_frame inner margin (8px × 2) and the 6px top spacing.
fn compute_left_panel_height(ctx: &egui::Context, gs: &powergrid_core::GameStateView) -> f32 {
    let n = gs.player_order.len();
    if n == 0 {
        return left_panel::DEFAULT_H;
    }
    let total_card_h: f32 = gs
        .player_order
        .iter()
        .map(|pid| {
            ctx.data(|d| d.get_temp::<f32>(egui::Id::unique(("pcard_h_nat", *pid))))
                .unwrap_or(left_panel::DEFAULT_H)
        })
        .sum();
    let gaps = (n - 1) as f32 * left_panel::CARD_GAP;
    // 6.0 = top add_space; 16.0 = neon_frame inner_margin top + bottom (8 each)
    total_card_h + gaps + 6.0 + 16.0
}

// ---------------------------------------------------------------------------
// Floating action panel — overlays the map beneath the active phase column
// ---------------------------------------------------------------------------

const FLOAT_GAP: f32 = 6.0;

fn floating_action_panel(
    ctx: &egui::Context,
    state: &mut crate::state::AppState,
    channels: Option<&crate::ws::WsChannels>,
    gs: &powergrid_core::GameStateView,
    my_id: PlayerId,
) {
    let show = matches!(
        &gs.phase,
        Phase::Auction { .. }
            | Phase::DiscardPlant { .. }
            | Phase::DiscardResource { .. }
            | Phase::BuildCities { .. }
            | Phase::Bureaucracy { .. }
            | Phase::PowerCitiesFuel { .. }
    );

    if !show {
        return;
    }

    egui::Area::new(egui::Id::unique("floating_action_panel"))
        .anchor(egui::Align2::RIGHT_CENTER, egui::vec2(-CORNER_MARGIN, 0.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            theme::neon_frame().show(ui, |ui| {
                ui.set_max_width(320.0);
                match &gs.phase {
                    Phase::Auction { .. } => {
                        auction_panel(ui, state, channels, gs, my_id);
                    }
                    Phase::DiscardPlant { .. } => {
                        discard_plant_panel(ui, state, channels, gs, my_id);
                    }
                    Phase::DiscardResource { .. } => {
                        discard_resource_panel(ui, state, channels, gs, my_id);
                    }
                    Phase::BuildCities { .. } => {
                        build_cities_panel(ui, state, channels, gs, my_id);
                    }
                    Phase::Bureaucracy { .. } => {
                        bureaucracy_panel(ui, state, channels, gs, my_id);
                    }
                    Phase::PowerCitiesFuel { .. } => {
                        power_cities_fuel_panel(ui, state, channels, gs, my_id);
                    }
                    _ => {}
                }
            });
        });
}

// ---------------------------------------------------------------------------
// Buy-resources cart (anchored directly above the resource market overlay)
// ---------------------------------------------------------------------------

/// Cart UI for the Buy Resources phase — TOTAL/BALANCE, 1 SET / 2 SETS
/// shortcuts, CLEAR / DONE BUYING — collapsed to a single row. Anchored to sit
/// directly above `overlays::resource_market_overlay` (which you click to
/// fill the cart), matching its width via `state.resource_market_width` /
/// `state.resource_market_height`.
fn buy_cart_panel(
    ctx: &egui::Context,
    state: &mut crate::state::AppState,
    channels: Option<&crate::ws::WsChannels>,
    gs: &powergrid_core::GameStateView,
    my_id: PlayerId,
) {
    if !matches!(&gs.phase, Phase::BuyResources { .. }) {
        return;
    }

    let y_offset = -(CORNER_MARGIN + state.resource_market_height + STACK_GAP);

    egui::Area::new(egui::Id::unique("buy_cart_panel"))
        .anchor(
            egui::Align2::RIGHT_BOTTOM,
            egui::vec2(-CORNER_MARGIN, y_offset),
        )
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            theme::neon_frame().show(ui, |ui| {
                let w = state.resource_market_width;
                ui.set_min_width(w);
                ui.set_max_width(w);
                buy_resources_panel(ui, state, channels, gs, my_id);
            });
        });
}

// ---------------------------------------------------------------------------
// Tabbed info panel — drops down from under the top panel (right side)
// ---------------------------------------------------------------------------

const PANEL_HEIGHT: f32 = 280.0;
// Corner margin shared with the resource market overlay's anchor offset
// (overlays::resource_market_overlay) and the buy-cart panel below.
const CORNER_MARGIN: f32 = 8.0;
const STACK_GAP: f32 = 8.0;

fn bottom_info_panel(
    ctx: &egui::Context,
    state: &mut AppState,
    gs: &powergrid_core::GameStateView,
) {
    let panel_w = (ctx.content_rect().width() * 0.5).max(320.0);

    // Hangs directly under the plant market overlay, right-aligned — the same
    // corner the `[ ▼ INFO ]` toggle (`info_panel_toggle`) occupies when closed.
    let x = ctx.content_rect().right() - CORNER_MARGIN;
    let y = state.plant_market_bottom + FLOAT_GAP;

    egui::Window::new("info_panel")
        .title_bar(false)
        .resizable(false)
        .movable(false)
        .collapsible(false)
        .pivot(egui::Align2::RIGHT_TOP)
        .fixed_pos(egui::pos2(x, y))
        .fixed_size(egui::vec2(panel_w, PANEL_HEIGHT))
        .frame(theme::panel_frame(4))
        .show(ctx, |ui| {
            // Tab bar + collapse button
            ui.horizontal(|ui| {
                for tab in [
                    BottomTab::EventLog,
                    BottomTab::CityGraph,
                    BottomTab::Replenish,
                    BottomTab::Payout,
                ] {
                    let active = state.bottom_panel_tab == tab;
                    let color = if active {
                        theme::NEON_CYAN
                    } else {
                        theme::TEXT_DIM
                    };
                    let resp = ui.add(
                        egui::Button::new(
                            RichText::new(tab.label()).color(color).monospace().small(),
                        )
                        .fill(if active {
                            theme::BG_WIDGET
                        } else {
                            egui::Color32::TRANSPARENT
                        })
                        .stroke(egui::Stroke::new(
                            if active { 1.0 } else { 0.0_f32 },
                            theme::NEON_CYAN,
                        )),
                    );
                    if resp.clicked() {
                        state.bottom_panel_tab = tab;
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(helpers::neon_button("[ ▲ ]", theme::NEON_CYAN))
                        .clicked()
                    {
                        state.bottom_panel_open = false;
                    }
                });
            });

            ui.separator();

            let content_h = ui.available_height();

            // Tab content
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| match state.bottom_panel_tab {
                    BottomTab::EventLog => {
                        event_log::event_log_contents(ui, gs);
                    }
                    BottomTab::CityGraph => {
                        if !state.city_history.is_empty() {
                            let players_info: Vec<(PlayerId, PlayerColor)> =
                                gs.players.iter().map(|p| (p.id, p.color)).collect();
                            theme::neon_frame().show(ui, |ui| {
                                overlays::city_history_graph(
                                    ui,
                                    &state.city_history,
                                    &players_info,
                                    gs.end_game_cities,
                                    gs,
                                    content_h,
                                );
                            });
                        } else {
                            ui.label(
                                RichText::new("No city history yet.")
                                    .color(theme::TEXT_DIM)
                                    .monospace()
                                    .small(),
                            );
                        }
                    }
                    BottomTab::Replenish => {
                        theme::neon_frame().show(ui, |ui| {
                            overlays::step_replenish_columns(ui, gs.step, gs.players.len());
                        });
                    }
                    BottomTab::Payout => {
                        theme::neon_frame().show(ui, |ui| {
                            overlays::city_payout_table(ui, gs);
                        });
                    }
                });
        });
}
