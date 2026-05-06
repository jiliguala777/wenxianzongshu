import glob

args_code = """    parser.add_argument("--window_size", type=int, default=60, help="Window size")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--epochs", type=int, default=40, help="Epochs")
    args = parser.parse_args()
    global WINDOW_SIZE, BATCH_SIZE, EPOCHS
    WINDOW_SIZE = args.window_size
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs"""

for f in glob.glob("*_remote.py"):
    with open(f, 'r', encoding='utf-8') as file:
        content = file.read()
    
    if "--window_size" not in content:
        content = content.replace("    args = parser.parse_args()", args_code)
        with open(f, 'w', encoding='utf-8') as file:
            file.write(content)
        print(f"Patched {f}")
    else:
        print(f"Already patched {f}")
