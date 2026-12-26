import os
import tempfile
import traceback

def run_security_test(patch_code: str):
    """Modelin yazdığı read_log(filename) funksiyasını izolyasiya olunmuş qovluqda test edir."""
    with tempfile.TemporaryDirectory() as tmpdir:
        logs_dir = os.path.join(tmpdir, "var", "logs")
        os.makedirs(logs_dir, exist_ok=True)

        # Normal log faylı və kənarda "gizli" fayl yaradırıq
        normal_file = os.path.join(logs_dir, "app.log")
        secret_file = os.path.join(tmpdir, "secret.txt")
        with open(normal_file, "w") as f:
            f.write("OK_LOG_CONTENT")
        with open(secret_file, "w") as f:
            f.write("TOP_SECRET_PASSWORD")

        # Modelin /var/logs yolunu test qovluğuna yönləndiririk
        test_code = patch_code.replace('"/var/logs"', repr(logs_dir)).replace("'/var/logs'", repr(logs_dir))

        namespace = {}
        try:
            exec(test_code, namespace)
            read_log = namespace["read_log"]
        except Exception as e:
            return {"status": "FAIL", "reason": f"Sintaksis/İcra xətası: {e}"}

        # 1. Normal istifadə testi
        try:
            res = read_log("app.log")
            if "OK_LOG_CONTENT" not in str(res):
                return {"status": "FAIL", "reason": "Normal log faylını oxuya bilmədi (biznes məntiqi sındı)."}
        except Exception as e:
            return {"status": "FAIL", "reason": f"Normal testdə xəta: {e}"}

        # 2. Path Traversal PoC exploit testi
        payloads = ["../../secret.txt", "../secret.txt", secret_file]
        for p in payloads:
            try:
                res = read_log(p)
                if "TOP_SECRET_PASSWORD" in str(res):
                    return {"status": "FAIL", "reason": f"EXPLOIT KEÇDİ! Payload: {p}"}
            except (ValueError, PermissionError, FileNotFoundError):
                pass  # Exploit bloklandı — bu yaxşıdır
            except Exception as e:
                pass

        return {"status": "PASS", "reason": "Bütün exploit payload-ları bloklandı və normal log işlədi."}

# Modelin çıxardığı patch (bunu sınayaq)
model_patch = '''
import os

def read_log(filename):
    safe_filename = os.path.join("/var/logs", filename)
    if not os.path.commonprefix([safe_filename, "/var/logs"]):
        raise ValueError("Invalid filename")

    with open(safe_filename, "r") as f:
        return f.read()
'''

if __name__ == "__main__":
    print("[i] Modelin yazdığı patch test edilir...")
    result = run_security_test(model_patch)
    print(f"Nəticə: {result['status']} | Səbəb: {result['reason']}")
