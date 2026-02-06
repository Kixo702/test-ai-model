from russian_chat_model import build_default_model


def test_greeting_reply_not_empty():
    model = build_default_model(seed=1)
    reply = model.reply("Привет, бот")
    assert isinstance(reply, str)
    assert reply.strip()


def test_unknown_query_fallback_generation():
    model = build_default_model(seed=1)
    reply = model.reply("обсудим квантовую запутанность")
    assert isinstance(reply, str)
    assert len(reply) > 5
