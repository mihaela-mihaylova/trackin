"""Drawing the current frame: the image, the detections, the current
track's point in this frame, the lines of the current track, and the
preview of the linking distance."""

import os

import numpy as np
import pandas as pd
from napari.utils.colormaps.standardize_color import transform_color
from napari.utils.notifications import show_info

from .core.scoring import link_matrices

# the layers of the preview of the linking distance
LINKING_RADIUS = "linking_radius"
NEXT_FRAME = "next_frame_detections"
# the preview's colors for detections that can be linked to, and that cannot
REACHABLE_COLOR = "cyan"
UNREACHABLE_COLOR = "orange"
# shown on the image during the preview
PREVIEW_TEXT = ("Large circle: max linking distance\n"
                "Dotted circles: detections in the next frame\n"
                "Cyan: can be linked to the current track\n"
                "Orange: cannot be linked")
# napari has no dotted lines, so a dotted circle is drawn as a ring of dots:
# the positions of its dots around its middle (12 dots, 6 px away)
ANGLES = np.linspace(0, 2 * np.pi, 12, endpoint=False)
RING = 6 * np.column_stack([np.sin(ANGLES), np.cos(ANGLES)])


def add_image_layer(w):
    """Add the layer that shows the current frame's image, with a white line
    around it, so its edge shows against napari's dark background."""
    image_layer = w.viewer.add_image(w.state.images[w.state.current_frame], name='Image')
    image_layer.bounding_box.visible = True
    image_layer.bounding_box.line_color = 'white'
    image_layer.bounding_box.line_thickness = 1
    image_layer.bounding_box.opacity = 0.3  # mostly transparent, so it looks faint
    image_layer.bounding_box.points = False  # no dots at the corners


def update_image(w):
    """Update the displayed image and overlay CSV data without changing zoom level."""
    if w.state.images:
        # Store the current camera settings (zoom and center)
        current_zoom = w.viewer.camera.zoom
        current_center = w.viewer.camera.center

        if 'Image' in w.viewer.layers:
            # Just update the data of the existing image layer
            w.viewer.layers['Image'].data = w.state.images[w.state.current_frame]
        else:
            add_image_layer(w)

        # Restore the camera zoom and center position
        w.viewer.camera.zoom = current_zoom
        w.viewer.camera.center = current_center

    # Ensure the detections are loaded, then overlay points and lines
    if w.state.csv_loaded:
        # Get the frame number from the current image file name
        frame_number = int(os.path.splitext(os.path.basename(w.state.image_files[w.state.current_frame]))[0])
        # Ensure the frame number is within the range of the detections
        if 0 <= frame_number < w.state.session.detections.n_frames:
            frame_data = w.state.session.detections.frame(frame_number)
            # Also called for a frame without detections, so the previous
            # frame's points are cleared instead of staying on screen.
            # Only active detections are drawn; point_indices says which
            # detection each drawn point is.
            w.state.point_indices = [idx for idx, d in enumerate(frame_data) if d.active]
            overlay_points(w, pd.DataFrame({
                'y': [frame_data[idx].y for idx in w.state.point_indices],
                'x': [frame_data[idx].x for idx in w.state.point_indices],
            }))
        draw_linking_preview(w)


def overlay_points(w, frame_data):
    """Overlay circles on the image for each (x, y) in the frame data, with a separate layer for the track point.

    For a frame without detections the layers are emptied, so no points of
    another frame stay on screen."""
    # The click handlers are imported here rather than at the top, since
    # _interaction.py imports this file: imported at the top, each would wait
    # for the other to load first.
    from ._interaction import add_detection, delete_detection, on_click

    # Extract (y, x) positions from the dataframe: one row [y, x] per detection.
    # For a frame without detections this is an empty array with no rows,
    # which empties the layers below.
    points = np.array([frame_data['y'], frame_data['x']]).T
    curr_track = w.state.track
    if curr_track is None:
        show_info('No detections left.')
        # nothing is proposed: no detection is drawn as the track's
        curr_track = []
    
    # --- Main Points Layer ---
    if 'detections' in w.viewer.layers:
        points_layer = w.viewer.layers['detections']
        # Update only the data if it has changed
        if not np.array_equal(points_layer.data, points):
            points_layer.data = points
    else:
        points_layer = w.viewer.add_points(
            points,
            size=20,  # Default size for all detections
            face_color='transparent',
            border_color='white',
            border_width=1,
            border_width_is_relative=False,
            name='detections'
        )
        # Attach the click handlers, each called with the widget
        points_layer.mouse_drag_callbacks.append(lambda layer, event: delete_detection(w, layer, event))
        points_layer.mouse_drag_callbacks.append(lambda layer, event: add_detection(w, layer, event))
        points_layer.mouse_drag_callbacks.append(lambda layer, event: on_click(w, layer, event))

    # Prepare attributes for the main points layer
    border_colors = ['white'] * len(points)
    sizes = [20] * len(points)
    border_widths = [1] * len(points)

    # Check if track contains detection in this frame and apply custom styles for the track point
    frame = w.state.current_frame
    track_index = curr_track[frame] if frame < len(curr_track) else -1
    # the track's detection's place among the drawn points (-1: none)
    track_place = w.state.point_indices.index(track_index) if track_index in w.state.point_indices else -1
    if track_place != -1:
        border_colors[track_place] = 'yellow'
        sizes[track_place] = 35  # Increase the size of the track point
        border_widths[track_place] = 3  # Thicker border for the track point

    # --- Apply updates only if attributes have changed ---
    if not np.array_equal(points_layer.size, sizes):
        points_layer.size = sizes
    if not np.array_equal(points_layer.border_color, border_colors):
        points_layer.border_color = border_colors
    if not np.array_equal(points_layer.border_width, border_widths):
        points_layer.border_width = border_widths

    # --- Separate Track Point Layer ---
    # Check if there is a valid track point in this frame
    if track_place != -1:
        track_point = np.array([points[track_place]])  # Select only the current track point
    else:
        track_point = np.empty((0, 2))  # Empty array if no track point is present

    # Create or update the separate track point layer
    if 'track_point' in w.viewer.layers:
        track_layer = w.viewer.layers['track_point']
        if not np.array_equal(track_layer.data, track_point):
            track_layer.data = track_point
    else:
        track_layer = w.viewer.add_points(
            track_point,
            size=35,  # Larger size for the track point
            face_color='transparent',
            border_color='yellow',
            border_width=3,
            border_width_is_relative=False,
            name='track_point'
        )

    # --- Construct and update track lines ---
    track_points = []
    for t in range(len(curr_track)):
        track_idx = curr_track[t]
        if track_idx != -1:
            d = w.state.session.detections[(t, track_idx)]
            y, x = d.y, d.x
            track_points.append([y, x])

    if len(track_points) > 1:
        lines = np.array([[track_points[i], track_points[i + 1]] for i in range(len(track_points) - 1)])
        if 'track_lines' in w.viewer.layers:
            track_lines_layer = w.viewer.layers['track_lines']
            if not np.array_equal(track_lines_layer.data, lines):
                track_lines_layer.data = lines
                # Once the layer has been emptied, napari takes new shapes
                # for polygons, which two points don't draw
                track_lines_layer.shape_type = 'line'
        else:
            # Create the shapes layer for the track lines if it doesn't exist
            w.viewer.add_shapes(
                lines,
                shape_type='line',
                edge_width=1,
                edge_color='white',
                name='track_lines',
                face_color='transparent'
            )
    else:
        if 'track_lines' in w.viewer.layers:
            w.viewer.layers['track_lines'].data = np.empty((0, 2, 2))

    # Set the points layer as active to enable further interactions
    w.viewer.layers.selection.active = points_layer


def draw_linking_preview(w):
    """Preview the linking distance while it is being changed.

    A circle of that radius is drawn around where the current track's
    detection in this frame is expected next (its position plus its
    displacement), and the next frame's detections are shown as dotted
    circles: cyan if the track's detection could be linked to them with the
    settings shown and the user's edits, orange otherwise. A text on the
    image explains them. Nothing is drawn when there is nothing to preview
    or the track has no detection in this frame."""
    params = w.preview_params()
    frame, track, session = w.state.current_frame, w.state.track, w.state.session
    circle, points, colors = np.empty((0, 2)), np.empty((0, 2)), []
    if params is not None and track and frame < len(track) and track[frame] != -1:
        d = session.detections[(frame, track[frame])]
        circle = np.array([[d.y + d.displ_y, d.x + d.displ_x]])
        if frame + 1 < session.detections.n_frames:
            _, allowed, _ = link_matrices(session.problem, frame, params)
            following = [(n.y, n.x, allowed[track[frame], i])
                         for i, n in enumerate(session.detections.frame(frame + 1)) if n.active]
            points = np.array([[y, x] for y, x, _ in following]).reshape(-1, 2)
            colors = [REACHABLE_COLOR if reachable else UNREACHABLE_COLOR for _, _, reachable in following]
    _show_circles(w.viewer, LINKING_RADIUS, circle, [2 * params.max_distance] if len(circle) else [],
                  [REACHABLE_COLOR] * len(circle))
    dots = np.array([point + dot for point in points for dot in RING]).reshape(-1, 2)
    _show_circles(w.viewer, NEXT_FRAME, dots, [1] * len(dots), np.repeat(colors, len(RING)).tolist(), filled=True)
    explanation = w.viewer.text_overlay
    explanation.text = PREVIEW_TEXT
    explanation.position = "top_left"
    explanation.font_size = 14
    explanation.visible = len(circle) > 0


def _show_circles(viewer, name, centers, sizes, colors, filled=False):
    """Draw circles, or dots if `filled`, in a layer of their own, which is
    only looked at: the detections layer stays the active one, as it takes
    the clicks."""
    if name not in viewer.layers:
        if len(centers):
            viewer.add_points(centers, size=sizes, border_color=colors, name=name,
                              face_color=colors if filled else 'transparent',
                              border_width=1, border_width_is_relative=False)
            viewer.layers.selection.active = viewer.layers['detections']
        return
    layer = viewer.layers[name]
    if not np.array_equal(layer.data, centers):
        layer.data = centers
    if len(centers):
        if not np.array_equal(layer.size, sizes):
            layer.size = sizes
        if not np.array_equal(layer.border_color, transform_color(colors)):
            layer.border_color = colors
        if filled and not np.array_equal(layer.face_color, transform_color(colors)):
            layer.face_color = colors
