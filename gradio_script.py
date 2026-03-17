import gradio as gr
import plotly.express as px
import pandas as pd

# Sample data
data = pd.DataFrame({
    "Category": ["A", "B", "C", "D"],
    "Values": [10, 20, 30, 40]
})

def bar_chart():
    fig = px.bar(data, x="Category", y="Values", title="Bar Chart Example")
    return fig

def pie_chart():
    fig = px.pie(data, names="Category", values="Values", title="Pie Chart Example")
    return fig

def line_chart():
    fig = px.line(data, x="Category", y="Values", title="Line Chart Example")
    return fig

# Gradio interface with plots on the same page
with gr.Blocks() as demo:
    with gr.Row():
        gr.Plot(bar_chart)
        gr.Plot(pie_chart)
        gr.Plot(line_chart)

demo.launch()