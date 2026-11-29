extends Node2D

const MISSION_DURATION := 60.0
const MAX_ENERGY := 100.0
const CAPTURE_COST := 15.0
const ENERGY_RECOVERY_PER_SECOND := 4.0
const DETECTED_RESET_RISK := 40.0
const HUD_BLUE := Color("#14517C")
const HUD_BLUE_LIGHT := Color("#2F7FC1")
const HUD_DANGER := Color("#D8383A")
const HUD_SUCCESS := Color("#96C37D")
const DEEP_BACKGROUND := Color("#0B1F33")

const ZONES: Array[Dictionary] = [
	{"name": "coral", "path": "res://assets/backgrounds/coral.jpg", "fallback_a": Color("#123653"), "fallback_b": Color("#6b415f")},
	{"name": "open_water", "path": "res://assets/backgrounds/open_water.jpg", "fallback_a": Color("#0B1F33"), "fallback_b": Color("#2F7FC1")},
	{"name": "rock", "path": "res://assets/backgrounds/rock.jpg", "fallback_a": Color("#182533"), "fallback_b": Color("#526170")},
	{"name": "sand", "path": "res://assets/backgrounds/sand.jpg", "fallback_a": Color("#1b5a71"), "fallback_b": Color("#b8a879")},
	{"name": "seaweed", "path": "res://assets/backgrounds/seaweed.jpg", "fallback_a": Color("#0d2b33"), "fallback_b": Color("#315f45")},
]

@onready var background: TextureRect = $Background
@onready var submarine: Sprite2D = $Submarine
@onready var api_client: Node = $ApiClient
@onready var title_label: Label = $UI/TopBar/TopBarMargin/TitleLabel
@onready var status_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/StatusLabel
@onready var zone_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/ZoneLabel
@onready var time_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/TimeLeftLabel
@onready var energy_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/EnergyLabel
@onready var energy_bar: ProgressBar = $UI/MissionPanel/MissionMargin/MissionVBox/EnergyBar
@onready var risk_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/DetectionRiskLabel
@onready var risk_bar: ProgressBar = $UI/MissionPanel/MissionMargin/MissionVBox/DetectionRiskBar
@onready var detected_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/DetectedCountLabel
@onready var predicted_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/PredictedLabel
@onready var confidence_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/ConfidenceLabel
@onready var stealth_score_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/StealthScoreLabel
@onready var stealth_level_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/StealthLevelLabel
@onready var combo_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/ComboLabel
@onready var feedback_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/FeedbackLabel
@onready var probabilities_label: Label = $UI/MissionPanel/MissionMargin/MissionVBox/ProbabilitiesLabel
@onready var top1_preview: TextureRect = $UI/PreviewPanel/PreviewMargin/PreviewVBox/Top1Preview
@onready var blended_preview: TextureRect = $UI/PreviewPanel/PreviewMargin/PreviewVBox/BlendedPreview
@onready var controls_label: Label = $UI/ControlsPanel/ControlsMargin/ControlsLabel
@onready var result_panel: PanelContainer = $UI/ResultPanel
@onready var result_label: Label = $UI/ResultPanel/ResultMargin/ResultVBox/ResultLabel

var _zone_index := 0
var _mission_time_left := MISSION_DURATION
var _energy := MAX_ENERGY
var _detection_risk := 0.0
var _detected_count := 0
var _current_stealth_score := 50.0
var _best_stealth_score := 0.0
var _stealth_scores: Array[float] = []
var _combo_count := 0
var _is_analyzing := false
var _mission_over := false
var _base_submarine_texture: Texture2D


func _ready() -> void:
	_base_submarine_texture = submarine.texture
	api_client.analyze_completed.connect(_on_analyze_completed)
	api_client.analyze_failed.connect(_on_analyze_failed)
	_apply_ui_theme()
	_reset_mission_state()
	_load_zone(_zone_index)
	_update_hud()


func _process(delta: float) -> void:
	if _mission_over:
		return

	_mission_time_left = max(0.0, _mission_time_left - delta)
	_energy = min(MAX_ENERGY, _energy + ENERGY_RECOVERY_PER_SECOND * delta)

	# Enemy scanner pressure reacts to the latest camouflage quality.
	var risk_growth: float = clamp((100.0 - _current_stealth_score) * 0.03, 0.2, 2.5)
	_detection_risk += risk_growth * delta
	if _detection_risk >= 100.0:
		_detected_count += 1
		_detection_risk = DETECTED_RESET_RISK
		_set_status("DETECTED")
		feedback_label.text = "Feedback: Enemy scanner locked on. Risk reset to 40."

	if _mission_time_left <= 0.0:
		_finish_mission()

	_update_hud()


func _unhandled_input(event: InputEvent) -> void:
	if not (event is InputEventKey) or not event.pressed or event.echo:
		return
	match event.keycode:
		KEY_SPACE:
			capture_environment()
		KEY_R:
			reset_mission()
		KEY_B:
			switch_zone()


func capture_environment() -> void:
	if _mission_over or _is_analyzing:
		return
	if _energy < CAPTURE_COST:
		_set_status("Insufficient Energy")
		feedback_label.text = "Feedback: Insufficient Energy. Wait for recharge."
		return

	_energy -= CAPTURE_COST
	_is_analyzing = true
	_set_status("Analyzing")
	var zone_path: String = str(ZONES[_zone_index]["path"])
	var absolute_path: String = ProjectSettings.globalize_path(zone_path)
	api_client.analyze_image_path(absolute_path)
	_update_hud()


func reset_mission() -> void:
	submarine.reset_texture(_base_submarine_texture)
	top1_preview.texture = null
	blended_preview.texture = null
	result_panel.visible = false
	_reset_mission_state()
	_load_zone(_zone_index)
	_update_hud()


func switch_zone() -> void:
	if _mission_over:
		return
	_zone_index = (_zone_index + 1) % ZONES.size()
	_load_zone(_zone_index)
	submarine.reset_texture(_base_submarine_texture)
	_set_status("Current Zone: %s" % _current_zone_name())
	feedback_label.text = "Feedback: Background zone changed. Capture again to adapt."
	_update_hud()


func _reset_mission_state() -> void:
	_mission_time_left = MISSION_DURATION
	_energy = MAX_ENERGY
	_detection_risk = 0.0
	_detected_count = 0
	_current_stealth_score = 50.0
	_best_stealth_score = 0.0
	_stealth_scores.clear()
	_combo_count = 0
	_is_analyzing = false
	_mission_over = false
	predicted_label.text = "Predicted class: -"
	confidence_label.text = "Confidence: -"
	stealth_score_label.text = "Stealth Score: -"
	stealth_level_label.text = "Stealth Level: -"
	combo_label.text = "Combo: -"
	feedback_label.text = "Feedback: Awaiting capture."
	probabilities_label.text = "Class probabilities will appear here."
	_set_status("Mission Active")


func _load_zone(index: int) -> void:
	var zone: Dictionary = ZONES[index]
	var zone_path: String = str(zone["path"])
	if ResourceLoader.exists(zone_path):
		var tex: Texture2D = load(zone_path)
		if tex != null:
			background.texture = tex
			return
	background.texture = _make_fallback_texture(zone["fallback_a"], zone["fallback_b"])


func _make_fallback_texture(color_a: Color, color_b: Color) -> Texture2D:
	var gradient: Gradient = Gradient.new()
	gradient.set_color(0, color_a)
	gradient.set_color(1, color_b)
	var texture: GradientTexture2D = GradientTexture2D.new()
	texture.width = 1280
	texture.height = 720
	texture.gradient = gradient
	texture.fill = GradientTexture2D.FILL_LINEAR
	texture.fill_from = Vector2(0, 0)
	texture.fill_to = Vector2(1, 1)
	return texture


func _on_analyze_completed(result: Dictionary) -> void:
	_is_analyzing = false
	var stealth_score: float = float(result.get("stealth_score", result.get("quality_score", 50.0)))
	_current_stealth_score = clamp(stealth_score, 0.0, 100.0)
	_best_stealth_score = max(_best_stealth_score, _current_stealth_score)
	_stealth_scores.append(_current_stealth_score)

	predicted_label.text = "Predicted class: %s" % result.get("predicted_class", "-")
	confidence_label.text = "Confidence: %.3f" % float(result.get("confidence", 0.0))
	stealth_score_label.text = "Stealth Score: %.0f / 100" % _current_stealth_score
	stealth_level_label.text = "Stealth Level: %s" % result.get("stealth_level", "-")
	probabilities_label.text = _format_probabilities(result.get("probabilities", {}))

	var submarine_path := _response_path(result, "camouflaged_submarine_abs_path", "camouflaged_submarine_path")
	var top1_path := _response_path(result, "top1_pattern_abs_path", "top1_pattern_path")
	var blended_path := _response_path(result, "blended_pattern_abs_path", "blended_pattern_path")
	submarine.apply_camouflage_texture(submarine_path)
	top1_preview.texture = _load_external_texture(top1_path)
	blended_preview.texture = _load_external_texture(blended_path)

	_update_combo_feedback(_current_stealth_score, str(result.get("feedback", "")))
	_set_status("Camouflage Applied")
	_update_hud()


func _on_analyze_failed(message: String) -> void:
	_is_analyzing = false
	_set_status("API Offline")
	feedback_label.text = "Feedback: %s" % message
	_update_hud()


func _update_combo_feedback(stealth_score: float, api_feedback: String) -> void:
	if stealth_score >= 75.0:
		_combo_count += 1
	else:
		_combo_count = 0

	if stealth_score >= 90.0:
		combo_label.text = "Combo: Perfect Adaptation"
	elif _combo_count >= 2:
		combo_label.text = "Combo: Camouflage Combo x%s" % _combo_count
	elif stealth_score < 60.0:
		combo_label.text = "Combo: Poor Match"
	else:
		combo_label.text = "Combo: Stable"

	feedback_label.text = "Feedback: %s" % (combo_label.text.replace("Combo: ", "") if api_feedback == "" else api_feedback)


func _finish_mission() -> void:
	_mission_over = true
	_is_analyzing = false
	_mission_time_left = 0.0
	_set_status("Mission Result")
	var average := _average_stealth_score()
	var rank := _rank_for_result(average)
	result_label.text = "Mission Complete\n\nAverage Stealth Score: %.1f\nBest Stealth Score: %.1f\nDetected Count: %s\nRank: %s" % [
		average,
		_best_stealth_score,
		_detected_count,
		rank,
	]
	result_panel.visible = true
	_update_hud()


func _average_stealth_score() -> float:
	if _stealth_scores.is_empty():
		return 0.0
	var total := 0.0
	for score in _stealth_scores:
		total += score
	return total / float(_stealth_scores.size())


func _rank_for_result(average: float) -> String:
	if average >= 85.0 and _detected_count == 0:
		return "S"
	if average >= 75.0:
		return "A"
	if average >= 65.0:
		return "B"
	return "C"


func _update_hud() -> void:
	zone_label.text = "Current Zone: %s" % _current_zone_name()
	time_label.text = "Time Left: %02d" % int(ceil(_mission_time_left))
	energy_label.text = "Energy: %03d / 100" % int(round(_energy))
	energy_bar.value = _energy
	risk_label.text = "Detection Risk: %03d / 100" % int(round(_detection_risk))
	risk_bar.value = _detection_risk
	detected_label.text = "Detected Count: %s" % _detected_count
	risk_bar.modulate = HUD_DANGER if _detection_risk >= 75.0 else HUD_BLUE_LIGHT
	energy_bar.modulate = HUD_SUCCESS if _energy >= CAPTURE_COST else HUD_DANGER


func _current_zone_name() -> String:
	return str(ZONES[_zone_index]["name"])


func _response_path(result: Dictionary, absolute_key: String, relative_key: String) -> String:
	if result.has(absolute_key):
		return str(result[absolute_key])
	var rel_path: String = str(result.get(relative_key, ""))
	if rel_path == "":
		return ""
	return ProjectSettings.globalize_path("res://../../" + rel_path)


func _load_external_texture(path: String) -> Texture2D:
	if path == "":
		return null
	var img: Image = Image.new()
	var err: Error = img.load(path)
	if err != OK:
		push_warning("Could not load result texture: %s" % path)
		return null
	return ImageTexture.create_from_image(img)


func _format_probabilities(probabilities: Dictionary) -> String:
	if probabilities.is_empty():
		return "Class probabilities unavailable."
	var keys := probabilities.keys()
	keys.sort()
	var lines := PackedStringArray()
	lines.append("Class probabilities:")
	for key in keys:
		var value: float = float(probabilities[key])
		var blocks: int = int(round(value * 12.0))
		var bar := ""
		for i in range(12):
			bar += "|" if i < blocks else "."
		lines.append("%s  %.3f  %s" % [key, value, bar])
	return "\n".join(lines)


func _set_status(status: String) -> void:
	status_label.text = "Status: %s" % status


func _apply_ui_theme() -> void:
	background.self_modulate = Color(1, 1, 1, 1)
	title_label.text = "Submarine Camouflage Challenge"
	controls_label.text = "WASD / Arrow Keys: Move\nSpace: Capture & Apply Camouflage\nB: Switch Background\nR: Reset Mission"

	var panel_style := StyleBoxFlat.new()
	panel_style.bg_color = Color(HUD_BLUE.r, HUD_BLUE.g, HUD_BLUE.b, 0.78)
	panel_style.border_color = Color(HUD_BLUE_LIGHT.r, HUD_BLUE_LIGHT.g, HUD_BLUE_LIGHT.b, 0.65)
	panel_style.border_width_left = 1
	panel_style.border_width_top = 1
	panel_style.border_width_right = 1
	panel_style.border_width_bottom = 1
	panel_style.corner_radius_top_left = 8
	panel_style.corner_radius_top_right = 8
	panel_style.corner_radius_bottom_left = 8
	panel_style.corner_radius_bottom_right = 8

	var result_style: StyleBoxFlat = panel_style.duplicate()
	result_style.bg_color = Color(DEEP_BACKGROUND.r, DEEP_BACKGROUND.g, DEEP_BACKGROUND.b, 0.9)

	for panel_path in ["UI/TopBar", "UI/MissionPanel", "UI/PreviewPanel", "UI/ControlsPanel"]:
		get_node(panel_path).add_theme_stylebox_override("panel", panel_style)
	result_panel.add_theme_stylebox_override("panel", result_style)

	var bars: Array[ProgressBar] = [energy_bar, risk_bar]
	for bar in bars:
		bar.min_value = 0
		bar.max_value = 100
		bar.show_percentage = false

	var labels: Array[Label] = [
		title_label,
		$UI/MissionPanel/MissionMargin/MissionVBox/MissionTitle,
		status_label,
		zone_label,
		time_label,
		energy_label,
		risk_label,
		detected_label,
		predicted_label,
		confidence_label,
		stealth_score_label,
		stealth_level_label,
		combo_label,
		feedback_label,
		probabilities_label,
		$UI/PreviewPanel/PreviewMargin/PreviewVBox/PreviewTitle,
		$UI/PreviewPanel/PreviewMargin/PreviewVBox/Top1Label,
		$UI/PreviewPanel/PreviewMargin/PreviewVBox/BlendedLabel,
		controls_label,
		result_label,
	]
	for label in labels:
		label.add_theme_color_override("font_color", Color(0.92, 0.97, 1.0))
