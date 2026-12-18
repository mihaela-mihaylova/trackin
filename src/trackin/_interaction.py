"""The user's actions on the image and their shortcuts, turned into calls
on the tracking session: right-click or D deletes a detection, Shift-click
adds one, left-click puts a detection on the current track, Shift-Q accepts
the track, W fixes the track up to the current frame in its current form,
Shift-Z deletes it, and X deletes the current detection's connections.
After a change it hands the leftover detections and any accepted track to
core/io.py, which writes them to the output files."""

import os

from napari.utils.notifications import show_info
from qtpy.QtCore import QTimer

from ._layers import update_image
from .core.io import append_to_combined_file, append_to_session_file, write_leftover_file


def save_accepted_track(w):
    """Write the track just accepted to the session file, and to the
    combined file once a track file has been added."""
    session = w.state.session
    track_no = len(session.accepted)
    track = session.accepted[-1]
    append_to_session_file(os.path.join(w.state.output_folder, w.state.session_file),
                           track_no, track, session.detections)
    if w.state.max_prior_track_id is not None:
        append_to_combined_file(os.path.join(w.state.output_folder, w.state.combined_file),
                                w.state.max_prior_track_id + track_no, track,
                                session.detections, w.state.combined_extra_columns)

def save_leftover_file(w):
    """Write the session's available detections to the leftover file
    (nothing before a detections file is loaded, as there is no file name)."""
    session = w.state.session
    if w.state.leftover_file:
        write_leftover_file(os.path.join(w.state.output_folder, w.state.leftover_file),
                            session.detections)

def use_proposed_track(w):
    """The track being edited becomes a copy of the session's newly
    proposed track (None when no track is left). Clicks then change this
    copy, not the session's proposal."""
    proposal = w.state.session.proposal
    w.state.track = None if proposal is None else list(proposal)

def show_messages(messages):
    """Show the messages returned by the tracking session's actions
    (e.g. 'Accepted track.') as napari notifications."""
    for message in messages:
        show_info(message)


def _clicked_detection(w, layer, event):
    """The detection under the mouse (its index in the frame shown), or None
    if the click is not on a detection."""
    point = layer.get_value(event.position, world=True)
    if point is None or not 0 <= point < len(w.state.point_indices):
        return None
    return w.state.point_indices[point]


def delete_detection(w, layer, event=None, use_key=False):
    """Delete detection or track detection based on right-click or 'D' key."""
    clicked_index = None
    # Determine the clicked index based on input type
    if not use_key:  # Called from mouse event
        if event.button != 2:  # Not a right-click: nothing to do here, let the
            return              # event fall through to napari's default pan/zoom.
        print(f'clicked position:{event.position}')
        clicked_index = _clicked_detection(w, layer, event)
        if clicked_index is None:
            return  # No valid point was clicked, exit
    else:  # Called using the 'D' key
        curr_track = w.state.track
        # e.g. right after images are reloaded, before a new CSV is loaded
        if not curr_track:
            print("No detections loaded to delete with 'D' key.")
            return
        if curr_track[w.state.current_frame] != -1:
            clicked_index = curr_track[w.state.current_frame]  # Use the tracked index if available
        else:
            print("No detection found to delete with 'D' key.")
            return

    # If a valid point is found, determine if it's part of a track or a standard detection
    if clicked_index is not None:
        curr_track = w.state.track
        if curr_track[w.state.current_frame] == clicked_index:
            # Call the function for deleting track detection
            delete_det_by_key(w, layer, clicked_index)
        else:
            delete_det_by_mouse(w, layer, clicked_index, event)

        w.refresh_stats()

    # Mark the event as handled if called from a mouse event, otherwise mouse gets locked
    if event is not None:
        event.handled = True

def delete_det_by_key(w, layer, clicked_index):
    """Delete track detection using the 'D' key (or right-click on it), and
    show the new proposed track from frame 0."""
    d = w.state.session.detections[(w.state.current_frame, clicked_index)]
    point_coords = [d.y, d.x]

    node_name = f'D_{w.state.current_frame}_{clicked_index}'
    w.state.session.delete_detection(w.state.current_frame, clicked_index)

    # Update the track state
    w.state.track[w.state.current_frame] = -1
    show_messages(w.state.session.propose())  # propose a new track without the deleted detection
    use_proposed_track(w)

    # Refresh the layer to update the visual display
    layer.refresh()
    # The new track can differ in earlier frames too, so show it from
    # frame 0, as after accepting a track or saving a segment
    w.state.current_frame = 0
    update_image(w)
    w.navigator.image_slider.image_index.value = w.state.current_frame  # Sync the slider value
    # Move keyboard focus off the slider's number box, back to the widget,
    # so keys like D and the arrows keep working
    w.focus()

    # save up-to-date version of the detections
    save_leftover_file(w)

    print(f"Removed node {node_name} with coordinates {point_coords}.")


def delete_det_by_mouse(w, layer, clicked_index, event):
    """Delete track detection using right-click."""
    d = w.state.session.detections[(w.state.current_frame, clicked_index)]
    point_coords = [d.y, d.x]

    node_name = f'D_{w.state.current_frame}_{clicked_index}'
    w.state.session.delete_detection(w.state.current_frame, clicked_index)

    layer.refresh()
    update_image(w)

    # save up-to-date version of the detections
    save_leftover_file(w)

    print(f"Removed node {node_name} with coordinates {point_coords}.")

    # Mark the event as handled to stop further processing
    event.handled = True
    return  # Exit here to stop any further mouse events

def on_click(w, layer, event):
    """Handle left mouse click and make clicked-on detection part of current track only if clicked directly on a point."""
    if w.state.new_point_added:
        # Ignore the click if a new point was just added
        return

    if event.button == 1:  # Check for left mouse button click
        clicked_index = _clicked_detection(w, layer, event)

        if clicked_index is not None:
            # If a valid point was clicked, update the track and go to the next image
            w.state.track[w.state.current_frame] = clicked_index
            w.navigator.next_image()
        else:
            print("Clicked outside of any detection point.")


def add_detection(w, layer, event):
    """Handle shift + left mouse click events to add a new point within image bounds."""
    if event.button == 1 and 'Shift' in event.modifiers:
        # Convert world coordinates to data coordinates (pixel coordinates)
        data_coords = layer.world_to_data(event.position)

        # Get the dimensions of the currently displayed image
        image_shape = w.state.images[w.state.current_frame].shape  # This gets (height, width) for the image

        # Ensure the click is within the image bounds
        if (0 <= data_coords[0] < image_shape[0]) and (0 <= data_coords[1] < image_shape[1]):
            # Append the new point to the layer's data in data coordinates (pixels)
            new_point = [int(data_coords[0]), int(data_coords[1])]  # [y, x] format

            # Add the new detection to the tracking data and the graph, then
            # draw the frame again, with the new point
            w.state.session.add_detection(w.state.current_frame, int(data_coords[0]), int(data_coords[1]))
            update_image(w)

            print(f"Added new point at data coordinates: {new_point}")

            # save up-to-date version of the detections
            save_leftover_file(w)

            # Set the flag to indicate a new point was added
            w.state.new_point_added = True

            # Use a QTimer to reset the flag after 200 milliseconds
            QTimer.singleShot(100, lambda: reset_new_point_flag(w))
            w.refresh_stats()
        else:
            print("Clicked outside the image bounds. Point not added.")

def acceptTrack(w, event=None):
    """Accept the current track and move to frame 0."""
    n_accepted = len(w.state.session.accepted)
    show_messages(w.state.session.accept_track(w.state.track))
    if len(w.state.session.accepted) > n_accepted:
        save_accepted_track(w)
    save_leftover_file(w)
    use_proposed_track(w)
    w.state.current_frame = 0  # Reset to the first frame (frame 0)
    update_image(w)  # Update the displayed image
    w.navigator.image_slider.image_index.value = w.state.current_frame  # Sync the slider value
    w.refresh_stats()
    # Refocus the widget after handling the event
    w.focus()

     
def saveSegment(w, event=None):
    print("saveSegment triggered!")  # Add this line to check if the function is called
    show_messages(w.state.session.save_segment(w.state.track, w.state.current_frame))
    use_proposed_track(w)
    w.state.current_frame = 0  # Reset to the first frame (frame 0)
    update_image(w)
    w.navigator.image_slider.image_index.value = w.state.current_frame  # Sync the slider value
    w.refresh_stats()
    # Refocus the widget after handling the event
    w.focus()

def deleteSegment(w, event=None):
    show_messages(w.state.session.delete_segment(w.state.track, w.state.current_frame))
    save_leftover_file(w)
    use_proposed_track(w)
    w.state.current_frame = 0  # Reset to the first frame (frame 0)
    update_image(w)  # Update the displayed image
    w.navigator.image_slider.image_index.value = w.state.current_frame  # Sync the slider value
    w.refresh_stats()
    # Refocus the widget after handling the event
    w.focus()

def deleteAllConnections(w, event=None):
    """Triggers the function which would delete all outgoing edges (apart from an X- or T-edge)"""
    show_messages(w.state.session.delete_all_connections(w.state.track, w.state.current_frame))
    update_image(w)
    w.refresh_stats()
    # Refocus the widget after handling the event
    w.focus()

def unassign_detection(w, event=None):
    """U: take the current frame's detection off the track being edited,
    leaving a gap there. The detection itself is kept, and nothing is
    proposed again; W then fixes the segment across the gap."""
    t = w.state.current_frame
    track = w.state.track
    if not track or t >= len(track) or track[t] < 0:
        print("No track detection in this frame to take off the track.")
        return
    track[t] = -1
    update_image(w)
    w.focus()

def reset_new_point_flag(w):
    """Reset the flag indicating a new point was added."""
    w.state.new_point_added = False
