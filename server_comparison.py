"""Six-condition comparison server; requires baseline and MiA avatars."""
from ofera.runtime.serving import main, make_init_payload, receive_message, send_message

if __name__ == '__main__':
    main(comparison=True)
