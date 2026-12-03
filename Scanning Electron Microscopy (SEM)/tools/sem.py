"""Interactive SEM nanoparticle size analysis for Jupyter."""
import io
import warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import ipywidgets as ipw
from IPython.display import display, clear_output, Image
from scipy import ndimage as ndi
from skimage import morphology, segmentation, measure, feature


def _upload_entries(value):
    if isinstance(value, dict):
        return list(value.values())
    return list(value or [])


def segment(image, contrast=3.0, background_size=41, threshold=0.06,
            min_size=30, min_distance=8, nm_per_pixel=1.0, exclude_edges=True, footer_percent=12):
    if nm_per_pixel <= 0:
        raise ValueError('Calibration must be greater than zero.')
    clahe = cv2.createCLAHE(clipLimit=float(contrast), tileGridSize=(8, 8))
    enhanced = clahe.apply(image)
    k = max(3, int(background_size) | 1)
    background = cv2.GaussianBlur(enhanced, (k, k), 0)
    corrected = cv2.subtract(background, enhanced)
    # Threshold is relative to 255; faint particles often need 0.03-0.10.
    # Preserve absolute contrast scale; avoid amplifying noise when image is flat.
    binary = corrected.astype(float) / 255.0 > threshold
    # Ignore the SEM metadata/scale-bar strip, not nanoparticles.
    footer_rows = int(image.shape[0] * footer_percent / 100)
    if footer_rows > 0:
        binary[-footer_rows:, :] = False
    # scikit-image 0.26 renamed these parameters; keep older versions supported.
    try:
        binary = morphology.remove_small_objects(binary, max_size=max(0, int(min_size)-1))
        binary = morphology.remove_small_holes(binary, max_size=9)
    except TypeError:
        binary = morphology.remove_small_objects(binary, min_size=int(min_size))
        binary = morphology.remove_small_holes(binary, area_threshold=10)
    distance = ndi.distance_transform_edt(binary)
    coords = feature.peak_local_max(distance, min_distance=max(1, int(min_distance)),
                                    labels=binary, exclude_border=False)
    markers = np.zeros(binary.shape, dtype=np.int32)
    if len(coords):
        markers[tuple(coords.T)] = np.arange(1, len(coords)+1)
    labels = segmentation.watershed(-distance, markers, mask=binary)
    edge = set(np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))) if exclude_edges else set()
    rows = []
    accepted = np.zeros_like(labels)
    for region in measure.regionprops(labels):
        if region.label in edge or region.area < min_size:
            continue
        accepted[labels == region.label] = region.label
        rows.append(dict(label=region.label, area_px2=region.area,
                         diameter_px=region.equivalent_diameter_area,
                         diameter_nm=region.equivalent_diameter_area * nm_per_pixel,
                         area_nm2=region.area * nm_per_pixel**2,
                         major_axis_nm=region.axis_major_length * nm_per_pixel,
                         minor_axis_nm=region.axis_minor_length * nm_per_pixel,
                         aspect_ratio=(region.axis_major_length / region.axis_minor_length
                                       if region.axis_minor_length else np.nan),
                         centroid_row=region.centroid[0], centroid_col=region.centroid[1]))
    columns = ['label','area_px2','diameter_px','diameter_nm','area_nm2','major_axis_nm',
               'minor_axis_nm','aspect_ratio','centroid_row','centroid_col']
    boundaries = segmentation.find_boundaries(accepted, mode='outer')
    particle_mask = accepted > 0
    return pd.DataFrame(rows, columns=columns), boundaries, particle_mask


class UI:
    def __init__(self):
        self.images = {}
        self.results = None
        self.boundaries = None
        self.particle_mask = None
        self.current_name = None
        self.upload = ipw.FileUpload(accept='.png,.jpg,.jpeg,.tif,.tiff,.bmp', multiple=True,
                                     description='Open SEM Images')
        self.selection = ipw.Dropdown(options=[], description='Image:', layout=ipw.Layout(width='420px'))
        self.clear_button = ipw.Button(description='Clear Images')
        style = {'description_width': '125px'}
        layout = ipw.Layout(width='360px')
        self.contrast = ipw.FloatSlider(value=3, min=1, max=10, step=.5, description='Contrast', style=style, layout=layout, continuous_update=False)
        self.background = ipw.IntSlider(value=41, min=11, max=151, step=2, description='Background size', style=style, layout=layout, continuous_update=False)
        self.threshold = ipw.FloatSlider(value=.06, min=.005, max=.4, step=.005, readout_format='.3f', description='Threshold', style=style, layout=layout, continuous_update=False)
        self.min_size = ipw.IntSlider(value=10, min=2, max=300, step=5, description='Minimum area', style=style, layout=layout, continuous_update=False)
        self.separation = ipw.IntSlider(value=8, min=2, max=30, description='Separation', style=style, layout=layout, continuous_update=False)
        self.scale = ipw.BoundedFloatText(value=1, min=.000001, max=1000000, description='nm/pixel', style=style)
        self.bins = ipw.IntSlider(value=20, min=5, max=100, description='Histogram bins', style=style, layout=layout, continuous_update=False)
        self.exclude_edges = ipw.Checkbox(value=True, description='Exclude edge particles')
        self.footer = ipw.IntSlider(value=12, min=0, max=25, description='Exclude bottom (%)', style=style, layout=layout, continuous_update=False)
        self.export = ipw.Button(description='Export Results', button_style='success')
        # Native image widget: assign PNG bytes directly; no callback display() calls.
        self.plot_image = ipw.Image(format='png', layout=ipw.Layout(width='100%', max_width='1600px', display='none'))
        self.summary = ipw.HTML(value='Load an SEM image to begin.')
        self.status = ipw.Output()
        self.upload.observe(self._on_upload, names='value')
        self.selection.observe(self._update, names='value')
        for w in (self.contrast, self.background, self.threshold, self.min_size,
                  self.separation, self.scale, self.bins, self.exclude_edges, self.footer):
            w.observe(self._update, names='value')
        self.clear_button.on_click(self._clear)
        self.export.on_click(self._export)
        display(ipw.VBox([
            ipw.HTML('<h3>SEM Nanoparticle Size Analysis</h3>'),
            ipw.HBox([self.upload, self.clear_button]), self.selection,
            self.contrast, self.background, self.threshold, self.min_size,
            self.separation, self.scale, self.bins, self.exclude_edges, self.footer,
            self.export, self.status, self.summary, self.plot_image]))
        self._update()

    def _on_upload(self, change):
        with self.status:
            clear_output(wait=True)
            for item in _upload_entries(change['new']):
                try:
                    name = item['name']
                    data = np.frombuffer(bytes(item['content']), dtype=np.uint8)
                    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
                    if image is None:
                        raise ValueError('Unsupported or invalid image')
                    self.images[name] = image
                except Exception as exc:
                    print(f'Could not load {item.get("name", "image")}: {exc}')
        old = self.selection.value
        self.selection.options = list(self.images)
        self.selection.value = old if old in self.images else (next(iter(self.images)) if self.images else None)
        self._update()

    def _clear(self, button):
        self.images.clear()
        self.selection.options = []
        self.results = self.boundaries = self.particle_mask = self.current_name = None
        self.upload.value = () if not isinstance(self.upload.value, dict) else {}
        self._update()

    def _update(self, change=None):
        name = self.selection.value
        if not name or name not in self.images:
            self.results = self.boundaries = self.particle_mask = self.current_name = None
            self.plot_image.value = b''
            self.plot_image.layout.display = 'none'
            self.summary.value = 'Select one or more SEM images using Open SEM Images.'
            return
        image = self.images[name]
        try:
            df, boundaries, particle_mask = segment(image, self.contrast.value, self.background.value,
                                     self.threshold.value, self.min_size.value,
                                     self.separation.value, self.scale.value,
                                     self.exclude_edges.value, self.footer.value)
            self.results, self.boundaries, self.particle_mask, self.current_name = df, boundaries, particle_mask, name
            fig, axes = plt.subplots(1, 3, figsize=(17, 5))
            axes[0].imshow(image, cmap='gray'); axes[0].set_title(name); axes[0].axis('off')
            axes[1].imshow(image, cmap='gray')
            overlay = np.zeros((*image.shape, 4), dtype=float)
            overlay[particle_mask] = (1, 0, 0, 0.85)
            overlay[boundaries] = (1, 0, 0, 1)
            axes[1].imshow(overlay)
            axes[1].set_title(f'Detected particles (N = {len(df)})'); axes[1].axis('off')
            if len(df):
                d = df.diameter_nm.to_numpy()
                mean, median = np.mean(d), np.median(d)
                sd = np.std(d, ddof=1) if len(d) > 1 else 0
                axes[2].hist(d, bins=self.bins.value, color='steelblue', edgecolor='black')
                axes[2].axvline(mean, color='red', ls='--', label=f'Mean {mean:.2f} nm')
                axes[2].axvline(median, color='green', ls=':', label=f'Median {median:.2f} nm')
                axes[2].legend()
                self.summary.value = f'N = {len(df)} | Mean = {mean:.2f} nm | Median = {median:.2f} nm | SD = {sd:.2f} nm'
            else:
                self.summary.value = 'No particles detected.'
                axes[2].text(.5, .5, 'No particles detected', ha='center', va='center', transform=axes[2].transAxes)
            axes[2].set(title='Particle size distribution', xlabel='Equivalent circular diameter (nm)', ylabel='Particle count')
            fig.tight_layout()
            # Render to PNG bytes to avoid Matplotlib widget-backend blank plots.
            buffer = io.BytesIO()
            fig.savefig(buffer, format='png', dpi=130, bbox_inches='tight')
            plt.close(fig)
            self.plot_image.value = buffer.getvalue()
            self.plot_image.layout.display = 'block'
            if self.scale.value == 1:
                self.summary.value += '<br><small>Calibration is 1 nm/pixel (default). Enter the measured scale before interpreting nm values.</small>'
        except Exception as exc:
            self.results = self.boundaries = self.particle_mask = self.current_name = None
            self.plot_image.value = b''
            self.plot_image.layout.display = 'none'
            self.summary.value = f'Analysis error: {exc}'

    def _export(self, button):
        with self.status:
            clear_output(wait=True)
            if self.results is None or self.current_name is None:
                print('Load and analyze an image first.')
                return
            from pathlib import Path
            stem = Path(self.current_name).stem
            csv = f'{stem}_particle_measurements.csv'
            outlines = f'{stem}_particle_outlines.png'
            histogram = f'{stem}_particle_histogram.png'
            self.results.to_csv(csv, index=False)
            img = cv2.cvtColor(self.images[self.current_name], cv2.COLOR_GRAY2BGR)
            # OpenCV uses BGR: blend accepted particle interiors with red.
            mask = self.particle_mask
            if mask is not None:
                img[mask] = np.round(0.15 * img[mask].astype(float) + 0.85 * np.array([0, 0, 255])).astype(np.uint8)
            img[self.boundaries] = (0, 0, 255)
            cv2.imwrite(outlines, img)
            if len(self.results):
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.hist(self.results.diameter_nm, bins=self.bins.value, color='steelblue', edgecolor='black')
                ax.set(xlabel='Equivalent circular diameter (nm)', ylabel='Particle count', title='Nanoparticle size distribution')
                fig.tight_layout(); fig.savefig(histogram, dpi=300); plt.close(fig)
                print(f'Saved: {csv}, {outlines}, {histogram}')
            else:
                print(f'Saved: {csv}, {outlines} (no particles for histogram)')
