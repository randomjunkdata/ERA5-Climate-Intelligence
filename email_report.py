import os,smtplib,ssl
from email.message import EmailMessage
from pathlib import Path
def main():
    names=["SMTP_HOST","SMTP_USER","SMTP_PASSWORD","EMAIL_TO"]
    if not all(os.environ.get(k) for k in names):
        print("Email disabled: configure all required secrets.");return
    msg=EmailMessage()
    msg["Subject"]="Daily temperature intelligence bulletin"
    msg["From"]=os.environ["SMTP_USER"];msg["To"]=os.environ["EMAIL_TO"]
    msg.set_content(Path("docs/bulletin.txt").read_text())
    with smtplib.SMTP_SSL(os.environ["SMTP_HOST"],int(os.getenv("SMTP_PORT") or "465"),context=ssl.create_default_context(),timeout=45) as s:
        s.login(os.environ["SMTP_USER"],os.environ["SMTP_PASSWORD"]);s.send_message(msg)
if __name__=="__main__":main()
