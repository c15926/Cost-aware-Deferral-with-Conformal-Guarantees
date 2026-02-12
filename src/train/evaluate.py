
import os, json, argparse, numpy as np, matplotlib.pyplot as plt

def main(exp_dir):
    path = os.path.join(exp_dir, "results.json")
    if not os.path.exists(path):
        print("No results.json found:", path); return
    with open(path,"r") as f:
        res = json.load(f)
    print(json.dumps(res, indent=2))

    if "id_test" in res and "rc_curve" in res["id_test"]:
        cov = np.array(res["id_test"]["rc_curve"]["coverage"])
        risk = np.array(res["id_test"]["rc_curve"]["risk"])
        plt.figure()
        plt.plot(cov, risk, marker="o")
        plt.xlabel("Coverage"); plt.ylabel("Risk (error on kept)")
        plt.title("Risk–Coverage (ID Test)")
        figp = os.path.join(exp_dir, "rc_curve_id_test.png")
        plt.savefig(figp, dpi=160, bbox_inches="tight")
        print("Saved", figp)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument('--exp_dir', required=True); args = ap.parse_args(); main(args.exp_dir)
