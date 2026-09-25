import tkinter as tk
from tkinter import simpledialog, messagebox, filedialog
import json
import os
from datetime import datetime

class SegmentAssignerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Line Segment Value Assigner")
        
        self.canvas_width = 900
        self.canvas_height = 900
        self.margin = 100
        
        self.rows = 9
        self.cols = 9
        
        self.preset_values = [-3.14,-3.14*3/4, -3.14/2, -3.14/4, 0.0, 3.14/4, 3.14/2, 3.14*3/4, 3.14]
        
        sorted_vals = sorted(self.preset_values)
        self.min_val = sorted_vals[0]
        self.max_val = sorted_vals[-1]
        
        n = len(sorted_vals)
        if n % 2 == 1:
            self.mid_val = sorted_vals[n // 2]
        else:
            self.mid_val = (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2.0
            
        self.current_tool_value = None
        
        self.nodes = {}
        self.edges = {} 
        self.line_ids = {}
        self.edge_to_line_id = {}
        self.text_ids = {}

        self.canvas = tk.Canvas(root, width=self.canvas_width, height=self.canvas_height, bg="white")
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        tool_frame = tk.Frame(root)
        tool_frame.pack(side=tk.TOP, fill=tk.X, pady=5)
        
        tk.Label(tool_frame, text="Assignment Mode: ").pack(side=tk.LEFT, padx=5)
        
        self.tool_buttons = {}
        
        btn = tk.Button(tool_frame, text="Manual Input", command=lambda: self.set_tool(None))
        btn.pack(side=tk.LEFT, padx=2)
        self.tool_buttons[None] = btn
        
        for val in self.preset_values:
            btn = tk.Button(tool_frame, text=str(val), command=lambda v=val: self.set_tool(v))
            btn.pack(side=tk.LEFT, padx=2)
            self.tool_buttons[val] = btn
            
        self.update_tool_buttons()

        btn_frame = tk.Frame(root)
        btn_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=10)

        self.reset_btn = tk.Button(btn_frame, text="Reset to 0.0", command=self.reset_values, bg="#ffdddd", padx=10)
        self.reset_btn.pack(side=tk.LEFT, padx=20)

        self.import_btn = tk.Button(btn_frame, text="Import JSON", command=self.import_data_json, bg="#ddddff", padx=10)
        self.import_btn.pack(side=tk.LEFT, padx=20)

        self.export_btn = tk.Button(btn_frame, text="Quick Export (JSON)", command=self.export_data_json, bg="#ddffdd", padx=20)
        self.export_btn.pack(side=tk.RIGHT, padx=20)

        self.generate_grid_topology()
        self.draw_network()

    def get_color_for_value(self, value):
        if value <= self.min_val:
            return "#FF0000"
        if value >= self.max_val:
            return "#0000FF"
            
        c_min = (255, 0, 0)
        c_mid = (128, 128, 128)
        c_max = (0, 0, 255)
        
        if value < self.mid_val:
            start = c_min
            end = c_mid
            ratio = (value - self.min_val) / (self.mid_val - self.min_val)
        else:
            start = c_mid
            end = c_max
            ratio = (value - self.mid_val) / (self.max_val - self.mid_val)
            
        r = int(start[0] + (end[0] - start[0]) * ratio)
        g = int(start[1] + (end[1] - start[1]) * ratio)
        b = int(start[2] + (end[2] - start[2]) * ratio)
        
        return f"#{r:02x}{g:02x}{b:02x}"

    def set_tool(self, value):
        self.current_tool_value = value
        self.update_tool_buttons()

    def update_tool_buttons(self):
        for val, btn in self.tool_buttons.items():
            if val == self.current_tool_value:
                btn.config(relief=tk.SUNKEN, bg="#aaddaa")
            else:
                btn.config(relief=tk.RAISED, bg="#f0f0f0")

    def generate_grid_topology(self):
        available_width = self.canvas_width - 2 * self.margin
        available_height = self.canvas_height - 2 * self.margin
        dx = available_width / (self.cols - 1)
        dy = available_height / (self.rows - 1)

        for r in range(self.rows):
            for c in range(self.cols):
                node_id = r * self.cols + c
                x = self.margin + c * dx
                y = self.margin + r * dy
                self.nodes[node_id] = (x, y)

        for r in range(self.rows):
            for c in range(self.cols):
                u = r * self.cols + c
                
                if c < self.cols - 1:
                    v = r * self.cols + (c + 1)
                    self.add_edge(u, v)

                if r < self.rows - 1:
                    v = (r + 1) * self.cols + c
                    self.add_edge(u, v)

                if r < self.rows - 1 and c < self.cols - 1 and (c+r) % 2 == 0:
                    v = (r + 1) * self.cols + (c + 1)
                    self.add_edge(u, v)

                if r + 1 < self.rows and c > 0 and (c+r) % 2 == 0:
                    v = (r + 1) * self.cols + (c - 1)
                    self.add_edge(u, v)

    def add_edge(self, u, v):
        edge_key = tuple(sorted((u, v)))
        if edge_key not in self.edges:
            self.edges[edge_key] = 0.0

    def draw_network(self):
        self.canvas.delete("all")
        self.line_ids.clear()
        self.edge_to_line_id.clear()
        self.text_ids.clear()

        for edge, value in self.edges.items():
            u, v = edge
            x1, y1 = self.nodes[u]
            x2, y2 = self.nodes[v]
            
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2

            line_color = self.get_color_for_value(value)

            line_id = self.canvas.create_line(x1, y1, x2, y2, width=3, fill=line_color, activefill="orange")
            
            text_id = self.canvas.create_text(mid_x, mid_y, text=str(round(value, 2)), fill="black", font=("Arial", 10, "bold"))
            
            bg_rect_id = self.canvas.create_rectangle(self.canvas.bbox(text_id), fill="white", outline="")
            self.canvas.tag_lower(bg_rect_id, text_id)
            
            self.line_ids[line_id] = edge
            self.edge_to_line_id[edge] = line_id
            self.text_ids[edge] = text_id
            
            self.canvas.tag_bind(line_id, "<Button-1>", lambda event, e=edge: self.edit_value(e))
            self.canvas.tag_bind(text_id, "<Button-1>", lambda event, e=edge: self.edit_value(e))
            self.canvas.tag_bind(bg_rect_id, "<Button-1>", lambda event, e=edge: self.edit_value(e))

        r = 10 
        for node_id, (cx, cy) in self.nodes.items():
            self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#4a90e2", outline="black")
            self.canvas.create_text(cx, cy, text=str(node_id), fill="white", font=("Arial", 8, "bold"))

    def edit_value(self, edge):
        current_val = self.edges[edge]
        
        if self.current_tool_value is not None:
            new_val = self.current_tool_value
        else:
            new_val = simpledialog.askfloat("Input", f"Enter value for segment {edge}:", initialvalue=current_val, parent=self.root)
        
        if new_val is not None:
            self.edges[edge] = new_val
            
            text_id = self.text_ids[edge]
            self.canvas.itemconfig(text_id, text=str(new_val))
            
            bg_rect_id = self.canvas.find_below(text_id)[0] 
            self.canvas.coords(bg_rect_id, self.canvas.bbox(text_id))
            
            if edge in self.edge_to_line_id:
                line_id = self.edge_to_line_id[edge]
                new_color = self.get_color_for_value(new_val)
                self.canvas.itemconfig(line_id, fill=new_color)

    def get_node_rc(self, node_id):
        return node_id // self.cols, node_id % self.cols

    def get_node_id(self, r, c):
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return r * self.cols + c
        return None

    def calculate_triangle_attributes(self, u, v):
        edge_type = ""
        ur, uc = self.get_node_rc(u)
        vr, vc = self.get_node_rc(v)
        
        if u > v:
            u, v = v, u
            ur, uc = vr, vc
            vr, vc = self.get_node_rc(v)

        idx1, idx2, idx3, idx4 = None, None, u, v

        if ur == vr and abs(uc - vc) == 1:
            edge_type = "Horizontal"
            # Cell Below (ur, uc)
            if (ur + uc) % 2 == 0: # Diagonal \
                idx1 = self.get_node_id(ur + 1, uc + 1)
            else: # Diagonal /
                idx1 = self.get_node_id(ur + 1, uc)
            
            # Cell Above (ur-1, uc)
            if (ur - 1 + uc) % 2 == 0: # Diagonal \
                idx2 = self.get_node_id(ur - 1, uc)
            else: # Diagonal /
                idx2 = self.get_node_id(ur - 1, uc + 1)
            
        elif uc == vc and abs(ur - vr) == 1:
            edge_type = "Vertical"
            # Cell Right (ur, uc)
            if (ur + uc) % 2 == 0: # Diagonal \
                idx2 = self.get_node_id(ur + 1, uc + 1)
            else: # Diagonal /
                idx2 = self.get_node_id(ur, uc + 1)

            # Cell Left (ur, uc-1)
            if (ur + uc - 1) % 2 == 0: # Diagonal \
                idx1 = self.get_node_id(ur, uc - 1)
            else: # Diagonal /
                idx1 = self.get_node_id(ur + 1, uc - 1)

        elif uc + 1 == vc and ur + 1 == vr:
            edge_type = "Diagonal\\"
            idx1 = self.get_node_id(ur + 1, uc)
            idx2 = self.get_node_id(ur, uc + 1)
            
        elif uc - 1 == vc and ur + 1 == vr:
            edge_type = "Diagonal/"
            idx1 = self.get_node_id(ur, uc - 1)
            idx2 = self.get_node_id(ur + 1 , uc)

        return (idx1, idx2, idx3, idx4), edge_type

    def reset_values(self):
        if messagebox.askyesno("Confirm Reset", "Are you sure you want to reset all segments to 0.0?"):
            for edge in self.edges:
                self.edges[edge] = 0.0
            self.draw_network()

    def export_data_json(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"segments_{timestamp}.json"
        
        center_c = (self.cols - 1) / 2.0
        center_r = (self.rows - 1) / 2.0
        
        nodes_export = {}
        for node_id in self.nodes:
            r, c = self.get_node_rc(node_id)
            
            cart_x = float(c - center_c)
            cart_y = float(center_r - r)
            
            nodes_export[node_id] = (cart_x, cart_y)

        output_data = {
            "metadata": {
                "rows": self.rows,
                "cols": self.cols
            },
            "nodes": nodes_export,
            "edges": []
        }

        for edge, value in self.edges.items():
            attr_tuple, edge_type = self.calculate_triangle_attributes(edge[0], edge[1])
            edge_data = {
                "u": edge[0],
                "v": edge[1],
                "value": value,
                "attributes": attr_tuple,
                "edge_type": edge_type
            }
            output_data["edges"].append(edge_data)

        try:
            with open(filename, 'w') as f:
                json.dump(output_data, f, indent=4)
            messagebox.showinfo("Success", f"Saved to {filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save JSON: {e}")

    def import_data_json(self):
        file_path = filedialog.askopenfilename(
            title="Select JSON File",
            filetypes=[("JSON Files", "*.json"), ("All Files", "*.*")]
        )
        
        if not file_path:
            return

        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            if "metadata" in data:
                meta = data["metadata"]
                new_rows = meta.get("rows", self.rows)
                new_cols = meta.get("cols", self.cols)
                
                if new_rows != self.rows or new_cols != self.cols:
                    self.rows = new_rows
                    self.cols = new_cols
                    self.edges = {}
                    self.nodes = {}
                    self.generate_grid_topology()

            if "edges" in data:
                for edge_data in data["edges"]:
                    u = edge_data.get("u")
                    v = edge_data.get("v")
                    val = edge_data.get("value", 0.0)
                    
                    if u is not None and v is not None:
                        edge_key = tuple(sorted((u, v)))
                        if edge_key in self.edges:
                            self.edges[edge_key] = val
                            
            self.draw_network()
            messagebox.showinfo("Success", f"Loaded data from {os.path.basename(file_path)}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to import JSON: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = SegmentAssignerApp(root)
    root.mainloop()