extends Node

signal analyze_completed(result: Dictionary)
signal analyze_failed(message: String)

const API_URL := "http://127.0.0.1:8000/analyze"

var _http: HTTPRequest


func _ready() -> void:
    _http = HTTPRequest.new()
    add_child(_http)
    _http.request_completed.connect(_on_request_completed)


func analyze_image_path(image_path: String) -> void:
    var body := JSON.stringify({
        "image_path": image_path
    })
    var headers := PackedStringArray(["Content-Type: application/json"])
    var err := _http.request(API_URL, headers, HTTPClient.METHOD_POST, body)
    if err != OK:
        analyze_failed.emit("Failed to send request to Python API. Error code: %s" % err)


func _on_request_completed(result: int, response_code: int, _headers: PackedStringArray, body: PackedByteArray) -> void:
    if result != HTTPRequest.RESULT_SUCCESS:
        analyze_failed.emit("HTTP request failed. Make sure python src/game_api.py is running.")
        return
    if response_code != 200:
        analyze_failed.emit("Python API returned HTTP %s: %s" % [response_code, body.get_string_from_utf8()])
        return

    var parsed = JSON.parse_string(body.get_string_from_utf8())
    if typeof(parsed) != TYPE_DICTIONARY:
        analyze_failed.emit("Could not parse API JSON response.")
        return

    analyze_completed.emit(parsed)
