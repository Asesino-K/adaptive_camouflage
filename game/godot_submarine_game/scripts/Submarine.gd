extends Sprite2D

@export var speed := 360.0
@export var min_position := Vector2(80, 150)
@export var max_position := Vector2(880, 620)

var _base_y := 0.0
var _time := 0.0


func _ready() -> void:
    _base_y = position.y


func _process(delta: float) -> void:
    var direction := Vector2.ZERO

    if Input.is_key_pressed(KEY_LEFT) or Input.is_key_pressed(KEY_A):
        direction.x -= 1.0
    if Input.is_key_pressed(KEY_RIGHT) or Input.is_key_pressed(KEY_D):
        direction.x += 1.0
    if Input.is_key_pressed(KEY_UP) or Input.is_key_pressed(KEY_W):
        direction.y -= 1.0
    if Input.is_key_pressed(KEY_DOWN) or Input.is_key_pressed(KEY_S):
        direction.y += 1.0

    if direction.length() > 0.0:
        direction = direction.normalized()
        position += direction * speed * delta
        _base_y = position.y

    position.x = clamp(position.x, min_position.x, max_position.x)
    _base_y = clamp(_base_y, min_position.y, max_position.y)

    _time += delta
    position.y = clamp(_base_y + sin(_time * 1.8) * 5.0, min_position.y, max_position.y)


func apply_camouflage_texture(texture_path: String) -> void:
    var img := Image.new()
    var err := img.load(texture_path)
    if err != OK:
        push_warning("Could not load camouflage texture: %s" % texture_path)
        return
    texture = ImageTexture.create_from_image(img)
    scale = Vector2(0.34, 0.34)


func reset_texture(base_texture: Texture2D) -> void:
    texture = base_texture
    scale = Vector2(0.38, 0.38)
