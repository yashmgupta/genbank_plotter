import tkinter as tk
from tkinter import ttk, messagebox
import threading
from math import pi
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from Bio import Entrez, SeqIO
import numpy as np
import pandas as pd

# --- CONFIGURATION ---
Entrez.email = "example@example.com"  # Replace with your email

class MitoPlotterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Mitochondrial Genome Plotter")
        self.root.geometry("1100x950")

        # --- Styles ---
        style = ttk.Style()
        style.theme_use('clam')

        # --- Input Frame ---
        input_frame = ttk.Frame(root, padding="10")
        input_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(input_frame, text="GenBank Accession:").pack(side=tk.LEFT, padx=5)
        
        self.acc_entry = ttk.Entry(input_frame, width=20)
        self.acc_entry.pack(side=tk.LEFT, padx=5)
        self.acc_entry.insert(0, "OK504623.1") # Default value
        
        self.plot_btn = ttk.Button(input_frame, text="Fetch & Plot", command=self.start_plotting)
        self.plot_btn.pack(side=tk.LEFT, padx=5)

        self.status_var = tk.StringVar()
        self.status_var.set("Ready.")
        self.status_label = ttk.Label(input_frame, textvariable=self.status_var, foreground="gray")
        self.status_label.pack(side=tk.LEFT, padx=15)

        # --- Plot Frame ---
        self.plot_frame = ttk.Frame(root)
        self.plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Initialize figure with a polar projection
        self.fig = plt.Figure(figsize=(10, 10), dpi=100)
        self.ax = self.fig.add_subplot(111, projection='polar')
        
        # Adjust subplot parameters to reduce whitespace
        self.fig.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.05)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Toolbar
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def start_plotting(self):
        acc_id = self.acc_entry.get().strip()
        if not acc_id:
            messagebox.showwarning("Input Error", "Please enter a GenBank Accession Number.")
            return

        self.plot_btn.config(state=tk.DISABLED)
        self.status_var.set(f"Fetching {acc_id}...")
        self.status_label.config(foreground="blue")
        
        thread = threading.Thread(target=self.process_data, args=(acc_id,))
        thread.daemon = True
        thread.start()

    def fetch_genbank_data(self, acc_id):
        """Fetches and parses GenBank data into the list-of-dicts format"""
        try:
            handle = Entrez.efetch(db="nuccore", id=acc_id, rettype="gb", retmode="text")
            record = SeqIO.read(handle, "genbank")
            handle.close()
        except Exception as e:
            raise Exception(f"Failed to fetch/parse GenBank ID {acc_id}. Error: {e}")
        
        genes = []
        total_len = len(record.seq)
        description = record.description
        
        # Helper to simplify names
        def clean_name(n, t):
            if t == 'tRNA':
                if n.startswith("tRNA-"): n = n.replace("tRNA-", "")
                if len(n) > 3 and '-' in n: n = n.split('-')[-1]
                return n
            return n

        # Collect features
        types = ['CDS', 'tRNA', 'rRNA', 'D-loop', 'control_region']
        for f in record.features:
            if f.type in types:
                start = int(f.location.start)
                end = int(f.location.end)
                length = end - start
                
                # Name logic
                name = ""
                if 'gene' in f.qualifiers: name = f.qualifiers['gene'][0]
                elif 'product' in f.qualifiers: name = f.qualifiers['product'][0]
                
                # Type mapping
                ftype = 'PCG' if f.type == 'CDS' else f.type
                if f.type in ['D-loop', 'control_region']: ftype = 'CR'
                
                genes.append({
                    'name': clean_name(name, f.type),
                    'type': ftype,
                    'strand': f.location.strand or 1,
                    'start': start,
                    'end': end,
                    'len': length
                })

        gc_percent = round(
            ((record.seq.upper().count('G') + record.seq.upper().count('C')) / total_len) * 100,
            1,
        )
        organism = record.annotations.get('organism', description.split(',')[0])
        accession = record.id
        
        return genes, total_len, description, gc_percent, organism, accession

    def process_data(self, acc_id):
        try:
            # Fetch data dynamically for ANY Accession ID
            (
                genes,
                total_len,
                description,
                gc_percent,
                organism,
                accession,
            ) = self.fetch_genbank_data(acc_id)

            if not genes:
                raise Exception("No relevant features (CDS, tRNA, rRNA) found in this record.")

            # --- PANDAS LOGIC ---
            df = pd.DataFrame(genes)

            # Map real coordinates to 0-2pi angles
            # NOTE: We use actual start/end coordinates now, not cumsum.
            # This ensures gaps and overlaps are represented accurately for any genome.
            df['start_angle'] = (df['start'] / total_len) * 2 * np.pi
            df['end_angle'] = (df['end'] / total_len) * 2 * np.pi
            
            # Calculate width and mid-point
            # Handle origin crossing (wrapping around 0) if necessary (rare in linear gb files but good to be safe)
            df['width'] = df['end_angle'] - df['start_angle']
            df['mid_angle'] = df['start_angle'] + df['width'] / 2

            # Colors
            color_map = {
                'PCG': '#1f77b4', # Blue
                'tRNA': '#d9534f', # Red
                'rRNA': '#5cb85c', # Green
                'CR': '#7f7f7f'    # Grey
            }
            # Map colors safely
            df['color'] = df['type'].map(color_map).fillna('#999999')

            # 3. Update GUI
            self.root.after(
                0,
                lambda: self.draw_plot(
                    title=description,
                    accession=accession,
                    organism=organism,
                    total_len=total_len,
                    features=df,
                    gc_percent=gc_percent,
                ),
            )

        except Exception as e:
            self.root.after(0, lambda: self.show_error(str(e)))

    def draw_plot(self, title, accession, organism, total_len, features, gc_percent):
        self.ax.clear()

        # Remove any existing legends to prevent stacking
        for legend in list(self.fig.legends):
            legend.remove()

        # --- Layout / Styling ---
        self.fig.subplots_adjust(top=0.88, bottom=0.12, left=0.05, right=0.95)
        self.fig.patch.set_facecolor('white')
        self.ax.set_facecolor('white')
        self.ax.set_theta_zero_location('N')  # 0 degrees at top
        self.ax.set_theta_direction(-1)       # Clockwise
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for spine in self.ax.spines.values():
            spine.set_visible(False)

        outer_radius = 1.0
        track_height = 0.18
        inner_gap = 0.06
        label_offset = 0.05

        # Base ring backdrop
        self.ax.bar(
            x=0,
            height=(track_height * 2) + inner_gap,
            width=2 * pi,
            bottom=outer_radius - ((track_height * 2) + inner_gap),
            color='#ededed',
            edgecolor='none',
            linewidth=0,
            alpha=1,
            align='center'
        )

        for _, row in features.iterrows():
            width = row['width']
            if width <= 0:
                width += 2 * pi

            mid_angle = row['mid_angle'] % (2 * pi)
            strand = row['strand'] if row['strand'] in (1, -1) else 1

            if strand == 1:
                bottom = outer_radius - track_height
                text_radius = outer_radius + label_offset
            else:
                bottom = outer_radius - (track_height * 2) - inner_gap
                text_radius = bottom - label_offset

            self.ax.bar(
                x=mid_angle,
                height=track_height,
                width=width,
                bottom=bottom,
                color=row['color'],
                edgecolor='white',
                linewidth=0.6,
                align='center',
                alpha=0.95,
            )

            # Label the larger, more informative features
            if row['type'] in ['PCG', 'rRNA', 'CR'] and row['name']:
                rot_deg = np.degrees(mid_angle)
                if 90 < rot_deg < 270:
                    rot_deg += 180

                self.ax.text(
                    mid_angle,
                    text_radius,
                    row['name'],
                    rotation=rot_deg,
                    rotation_mode='anchor',
                    fontsize=8,
                    ha='center',
                    va='center',
                    color='#333333'
                )

        center_label = (
            f"{organism}\n"
            f"Accession: {accession}\n"
            f"{total_len:,} bp • GC {gc_percent:.1f}%"
        )
        self.ax.text(0, 0, center_label, ha='center', va='center', fontsize=10, fontweight='semibold')

        colors = {
            'PCG': '#1f77b4',
            'tRNA': '#d9534f',
            'rRNA': '#5cb85c',
            'CR': '#7f7f7f'
        }
        legend_elements = [
            plt.Rectangle((0, 0), 1, 1, color=colors['PCG'], label='Protein Coding'),
            plt.Rectangle((0, 0), 1, 1, color=colors['tRNA'], label='tRNA'),
            plt.Rectangle((0, 0), 1, 1, color=colors['rRNA'], label='rRNA'),
            plt.Rectangle((0, 0), 1, 1, color=colors['CR'], label='Control Region'),
        ]
        self.fig.legend(
            handles=legend_elements,
            loc='lower center',
            bbox_to_anchor=(0.5, 0.04),
            ncol=4,
            frameon=False,
            fontsize=9
        )

        main_title = f"Mitochondrial Genome of {organism}"
        short_desc = title.split(',')[0]
        subtitle = f"Accession {accession} • {total_len:,} bp"
        self.fig.suptitle(main_title, fontsize=15, fontweight='bold', y=0.97)
        self.ax.set_title(f"{short_desc}\n{subtitle}", fontsize=10, color='#4a4a4a', pad=20)

        self.ax.set_ylim(0, 1.2)

        self.canvas.draw()

        self.plot_btn.config(state=tk.NORMAL)
        self.status_var.set("Plot complete.")
        self.status_label.config(foreground="green")

    def show_error(self, message):
        self.plot_btn.config(state=tk.NORMAL)
        self.status_var.set("Error occurred.")
        self.status_label.config(foreground="red")
        messagebox.showerror("Error", message)

if __name__ == "__main__":
    root = tk.Tk()
    app = MitoPlotterApp(root)
    root.mainloop()