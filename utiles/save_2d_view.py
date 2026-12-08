from pathlib import Path
import numpy as np
import gc
import napari
import skimage.util as util


def save_2d_view(image_data, image_name, output_directory, labels=False, boxes=None, points=None, axes=False, zoom=0.8):

        output_directory = Path(output_directory)
        if not output_directory.exists():
            output_directory.mkdir(parents=True, exist_ok=False)
    
        if image_data.ndim == 4:
            image_data = image_data[:,0,:,:] # keep nuclei channel if the image is multichannel
        if image_data.dtype == bool:
            image_data = util.img_as_ubyte(image_data)

        ## flip the image
        image_data = np.flip(image_data, axis=0)
        z_size = image_data.shape[0]

        if points is not None:
            points = points.copy()
            points[:, 0] = z_size - 1 - points[:, 0]

        if boxes:
            boxes = [np.asarray(box).copy() for box in boxes]
            for box in boxes:
                box[:, 0] = z_size - 1 - box[:, 0]

        viewer = napari.Viewer(show=True, ndisplay=3)

        # Screenshot 1: up, grayscale
        if labels:
            layer = viewer.add_labels(image_data, name='nuclei', blending="additive",opacity=1.0)
        else:
            layer = viewer.add_image(image_data, name='nuclei', colormap='gray', blending='additive',opacity=1.0, scale=(1, 1, 1))

            # avoid blueish images
            #vmin, vmax = np.percentile(image_data, [1, 99])
            #layer.contrast_limits = (vmin, vmax)

            # add the colorbar
            layer.colorbar.visible = True

        # if box, add:
        if boxes:
            rng = np.random.default_rng(1)
            colors = rng.random((len(boxes), 3))
            for i in range(len(boxes)):
                viewer.add_shapes(
                    boxes[i],
                    shape_type='path',
                    edge_width=1,
                    edge_color=colors[i],
                    face_color='transparent',
                    name=f"box_{i}",
                )
        # if points, add:
        if points is not None:
            z_, y_, x_ = int(points[0][0]), int(points[0][1]), int(points[0][2])
            text_labels = [f"({z_}, {y_}, {x_})"]
            viewer.add_points(points, size = 15, face_color = 'magenta', text={'string': text_labels, 'size': 10, 'color': 'magenta', 'anchor': 'upper_left', 'translation':[-30,30,30]})
        # add the axes
        if axes:
            viewer.dims.set_axis_label(0, "z")
            viewer.dims.set_axis_label(1, "y")
            viewer.dims.set_axis_label(2, "x")
            viewer.axes.visible = True
        # add the scale bar
        viewer.scale_bar.visible = True
        viewer.scale_bar.unit = 'um'
        viewer.scale_bar.position = 'bottom_left'
        # camera angle
        viewer.reset_view()
        viewer.window.resize(1100, 700)
        viewer.camera.angles = (180, 0, 90)
        viewer.camera.zoom = zoom
        output_path = output_directory / f"up_gray_{image_name}.png"
        viewer.screenshot(path=output_path, canvas_only=True)

        # Screenshot 2: up, turbo
        if not labels:
            layer.colormap = 'turbo'
            output_path = output_directory / f"up_turbo_{image_name}.png"
            viewer.screenshot(path=output_path, canvas_only=True)

        # Screenshot 3: side, gray
        viewer.reset_view()
        viewer.window.resize(1100, 700)
        viewer.camera.angles = (180, -15, 10)
        
        viewer.camera.zoom = zoom
        if not labels:
            output_path = output_directory / f"side_turbo_{image_name}.png"
            viewer.screenshot(path=output_path, canvas_only=True)

        # Screenshot 4: side, gray
        if not labels:
            layer.colormap = 'gray'
        output_path = output_directory / f"side_gray_{image_name}.png"
        viewer.screenshot(path=output_path, canvas_only=True)

        # Screenshot 5: face, gray
        viewer.reset_view()
        viewer.camera.angles = (180, 0, 0)
        viewer.window.resize(1100, 700)
        viewer.camera.zoom = zoom
        output_path = output_directory / f"face_gray_{image_name}.png"
        viewer.screenshot(path=output_path, canvas_only=True)

        # Screenshot 6: face, turbo
        if not labels:
            layer.colormap = 'turbo'
            output_path = output_directory / f"face_turbo_{image_name}.png"
            viewer.screenshot(path=output_path, canvas_only=True)

        # Close
        viewer.close()

        # Free memory
        del viewer 
        gc.collect()