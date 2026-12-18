-- Every power plant a seat acquired during a game, in purchase order — not
-- just the ones still held at game end (game_player_plants). Backs the
-- "ever owned", "opening plants" (acquisition_order <= 3) and "transitional
-- plants" (replaced one plant, later replaced itself) metrics.
-- Games recorded before this migration simply have no rows here.
CREATE TABLE game_player_plant_history (
    game_id           UUID NOT NULL,
    finish_position   SMALLINT NOT NULL,
    acquisition_order SMALLINT NOT NULL,          -- 1-based purchase order for the seat
    plant_number      SMALLINT NOT NULL,
    kind              TEXT NOT NULL,
    capacity          SMALLINT NOT NULL,
    resource_cost     SMALLINT NOT NULL,
    price_paid        INTEGER NOT NULL,           -- winning bid
    acquired_round    INTEGER NOT NULL,
    replaced_plant    SMALLINT,                   -- plant discarded to make room; NULL if none
    discarded_round   INTEGER,                    -- NULL if held to game end
    PRIMARY KEY (game_id, finish_position, acquisition_order),
    FOREIGN KEY (game_id, finish_position)
        REFERENCES game_players (game_id, finish_position) ON DELETE CASCADE
);
CREATE INDEX game_player_plant_history_number_idx ON game_player_plant_history (plant_number);
