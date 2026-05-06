import os
import re

def format_num(value):
    try:
        return f"{float(value):.6f}"
    except Exception:
        return "N/A"

def extract_metrics(log_path):
    metrics = []
    if not os.path.exists(log_path):
        return metrics
        
    with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
        # find lines like: Test Metrics : {'MAE': 0.9755305647850037, 'RMSE': 1.2895486550708997, 'MAPE': 121.39719, 'CVRMSE': 32.29265097312734, 'R2': 0.7535967826843262}
        # and look for preceding "Running 0X_model..."
        content = f.read()
        
    runs = content.split("Running ")
    for block in runs[1:]:
        model_name_match = re.match(r"(0\d_[a-zA-Z0-9_+]+)", block)
        if not model_name_match:
            continue
        model_name = model_name_match.group(1).replace("_remote", "")
        if "remote" in model_name:
            continue
        
        test_metric_match = re.search(r"Test Metrics\s*:\s*\{([^}]+)\}", block)
        if test_metric_match:
            stats = test_metric_match.group(1)
            mae = re.search(r"'MAE':.*?([0-9.]+)", stats)
            rmse = re.search(r"'RMSE':.*?([0-9.]+)", stats)
            mape = re.search(r"'MAPE':.*?([0-9.]+)", stats)
            cvrmse = re.search(r"'CVRMSE':.*?([0-9.]+)", stats)
            r2 = re.search(r"'R2':.*?([\.0-9e-]+)", stats)
            if mae and rmse and mape and cvrmse and r2:
                metrics.append({
                    "Model": model_name.replace("+", "_"),
                    "MAE": mae.group(1),
                    "RMSE": rmse.group(1),
                    "MAPE": mape.group(1),
                    "CVRMSE": cvrmse.group(1),
                    "R2": r2.group(1)
                })
    return metrics

def main():
    m10 = extract_metrics("../run_10.log")
    m02 = extract_metrics("../run_10_02.log")
    
    # fallback if 04-07 are not structured under 'Running ...'
    # look at Metrics Summary table
    with open("../run_10.log", 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()
    
    # Try parsing the summary table if it exists
    table_lines = []
    in_table = False
    for line in content.split('\n'):
        if "Metrics Summary (Test Split)" in line:
            in_table = True
            table_lines = []
        if in_table:
            table_lines.append(line)
            if "Done and Cleaned Up!" in line or "All experiments finished" in line:
                in_table = False
                
    dict_metrics = {m["Model"]: m for m in m10}
    
    # Parse from table lines if we found any
    for line in table_lines:
        if "0" in line and "_" in line:
            parts = line.strip().split()
            if len(parts) >= 6 and parts[0].startswith("0"):
                model = parts[0]
                if model not in dict_metrics:
                    dict_metrics[model] = {
                        "Model": model,
                        "MAE": parts[1],
                        "RMSE": parts[2],
                        "MAPE": parts[3],
                        "CVRMSE": parts[4],
                        "R2": parts[5]
                    }
                    
    # Also parse from run_10_02 table!
    if os.path.exists("../run_10_02.log"):
        with open("../run_10_02.log", 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                if "0" in line and "_" in line:
                    parts = line.strip().split()
                    if len(parts) >= 6 and parts[0].startswith("0"):
                        if parts[0] == "02_CNN_GRU":
                            dict_metrics["02_CNN_GRU"] = {
                                "Model": parts[0],
                                "MAE": parts[1], "RMSE": parts[2], 
                                "MAPE": parts[3], "CVRMSE": parts[4], "R2": parts[5]
                            }
                            
    # Override 02
    if m02:
        # m02 usually has 02_CNN_GRU
        for mo in m02:
            if "02" in mo["Model"]:
                dict_metrics["02_CNN_GRU"] = mo

    final_rows = list(dict_metrics.values())
    def get_val(r):
        v = str(r["RMSE"]).strip()
        v = v.replace("np.float64(", "").replace("np.float32(", "").replace(")", "")
        try:
            return float(v)
        except:
            return float('inf')

    for r in final_rows:
        for k in ["MAE", "RMSE", "MAPE", "CVRMSE", "R2"]:
            v = str(r[k]).replace("np.float64(", "").replace("np.float32(", "").replace(")", "")
            r[k] = v
            
    final_rows.sort(key=get_val)
    
    output = "\n[data_10] Final Metrics Summary (Test Split - Updated with 02)\n"
    output += "-" * 93 + "\n"
    header = "{:<18} {:>12} {:>12} {:>12} {:>12} {:>12}\n".format(
        "Model", "MAE", "RMSE", "MAPE", "CVRMSE", "R2"
    )
    output += header
    output += "-" * 93 + "\n"
    for row in final_rows:
        line = "{:<18} {:>12} {:>12} {:>12} {:>12} {:>12}\n".format(
            row["Model"],
            format_num(row["MAE"]),
            format_num(row["RMSE"]),
            format_num(row["MAPE"]),
            format_num(row["CVRMSE"]),
            format_num(row["R2"]),
        )
        output += line
    output += "-" * 93 + "\n"
    
    print(output)
    
    # Append to run_10.log
    with open("../run_10.log", 'a', encoding='utf-8') as f:
        f.write(output)
        
if __name__ == '__main__':
    main()
