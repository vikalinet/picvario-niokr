#!/usr/bin/env bash
# Подключает cvlab.kalinet.tech к общему nginx-прокси на стенде Beget.
#
# Запускать НА СЕРВЕРЕ:  bash /opt/cvlab/cvlab-nginx.sh
#
# Прокси на этом сервере уже обслуживает другой проект (adventure): контейнер
# proxy-nginx-1 с сертификатом Let's Encrypt, конфиг /opt/proxy/nginx.conf.
# Скрипт делает ровно две вещи и обе обратимы:
#   1) выпускает сертификат для нового поддомена (существующий не трогает);
#   2) вставляет в http-блок server-секцию, помеченную BEGIN/END, — при
#      повторном запуске заменяет её, а не множит.
#
# Сертификат выпускается ДО правки конфига: без него nginx не поднимет 443,
# а проверка `nginx -t` с плохим конфигом здесь единственная защита от того,
# чтобы не уронить чужой работающий сайт.

set -euo pipefail

DOMAIN=cvlab.kalinet.tech
UPSTREAM=http://cvlab-app:8000      # имя сервиса в сети proxy-net
NGINX_CONF=/opt/proxy/nginx.conf
PROXY=proxy-nginx-1
CERTBOT=proxy-certbot-1
WEBROOT=/var/www/certbot            # тот же webroot, что у существующих сертификатов

[ "$(id -u)" = 0 ] || { echo "нужен root"; exit 1; }
docker ps --format '{{.Names}}' | grep -qx "$PROXY" || { echo "нет контейнера $PROXY"; exit 1; }
[ -f "$NGINX_CONF" ] || { echo "нет $NGINX_CONF"; exit 1; }

# --- 1. сертификат -----------------------------------------------------------
# --keep-until-expiring: если сертификат для имени уже есть, certbot ничего не
# меняет и выходит 0. Выпуск идёт через webroot, без остановки прокси.
if docker exec "$CERTBOT" certbot certificates 2>/dev/null | grep -q "Name: $DOMAIN"; then
    echo "сертификат $DOMAIN уже есть"
else
    echo "выпускаю сертификат $DOMAIN (DNS должен указывать на этот сервер)"
    docker exec "$CERTBOT" certbot certonly --webroot -w "$WEBROOT" -d "$DOMAIN" \
        --non-interactive --keep-until-expiring --agree-tos
fi

# --- 2. server-секция --------------------------------------------------------
BACKUP="$NGINX_CONF.bak.$(date +%Y%m%d-%H%M%S)"
cp -a "$NGINX_CONF" "$BACKUP"
echo "резервная копия конфига: $BACKUP"

# Конфиг примонтирован в контейнер прокси ОТДЕЛЬНЫМ файлом и в режиме read-only.
# И `sed -i`, и `mv` не правят файл на месте, а подменяют его новым (другой
# inode): контейнер продолжает видеть старый inode, а запись внутрь по новому
# пути упирается в read-only. Единственный безопасный приём — перекладывать
# содержимое перенаправлением `>`, которое сохраняет inode.
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT

# Предыдущая версия блока (если запускали раньше) убирается, ниже ставится новая.
sed "/# BEGIN $DOMAIN/,/# END $DOMAIN/d" "$NGINX_CONF" > "$TMP"
cat "$TMP" > "$NGINX_CONF"

BLOCK=$(cat <<EOF
    # BEGIN $DOMAIN
    # Добавлено deploy/cvlab/cvlab-nginx.sh. HTTP->HTTPS делает server по
    # умолчанию выше (он же отдаёт /.well-known/acme-challenge), здесь только 443.
    server {
        listen 443 ssl;
        http2 on;
        server_name $DOMAIN;

        ssl_certificate     /etc/letsencrypt/live/$DOMAIN/fullchain.pem;
        ssl_certificate_key /etc/letsencrypt/live/$DOMAIN/privkey.pem;
        ssl_protocols       TLSv1.2 TLSv1.3;
        ssl_ciphers         HIGH:!aNULL:!MD5;

        # Загрузка наборов идёт архивом фотографий целиком.
        client_max_body_size 500m;

        location / {
            set \$cvlab_upstream $UPSTREAM;
            proxy_pass \$cvlab_upstream;
            proxy_http_version 1.1;
            proxy_set_header Host              \$host;
            proxy_set_header X-Real-IP         \$remote_addr;
            proxy_set_header X-Forwarded-For   \$proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto \$scheme;
            # Очередь распознавания на CPU отвечает долго, 504 на фоновой задаче
            # был бы хуже, чем ожидание.
            proxy_connect_timeout 10s;
            proxy_send_timeout    3600s;
            proxy_read_timeout    3600s;
            proxy_buffering off;
        }
    }
    # END $DOMAIN
EOF
)

# Последняя закрывающая скобка файла — конец http-блока: секция вставляется
# перед ней. Если скобки нет, конфиг имеет другой формат и править его нельзя.
LAST_LINE=$(grep -n '}' "$NGINX_CONF" | tail -1 | cut -d: -f1)
[ -n "$LAST_LINE" ] || { echo "в $NGINX_CONF нет закрывающей скобки — формат не тот"; exit 1; }
head -n $((LAST_LINE - 1)) "$NGINX_CONF" > "$TMP"
printf '%s\n' "$BLOCK" >> "$TMP"
tail -n +"$LAST_LINE" "$NGINX_CONF" >> "$TMP"
cat "$TMP" > "$NGINX_CONF"

# Синтаксис проверяется внутри контейнера; при ошибке конфиг возвращается из
# резервной копии — иначе под угрозой чужой сайт на этом же прокси.
if docker exec "$PROXY" nginx -t 2>&1; then
    docker exec "$PROXY" nginx -s reload
    # Проверка, что контейнер действительно видит блок: при рассинхроне inode
    # (например, правили в обход скрипта) reload пройдёт, но конфиг не изменится.
    if docker exec "$PROXY" grep -q "BEGIN $DOMAIN" /etc/nginx/nginx.conf; then
        echo "прокси перезагружен: https://$DOMAIN/app/"
    else
        echo "правка легла на хост, но контейнер её не видит (рассинхрон inode)."
        echo "Разово лечится пересозданием прокси: (cd /opt/proxy && docker compose up -d --force-recreate nginx)"
        echo "Прокси при этом простаивает 1-2 секунды, троньте его только согласовав с владельцами других сайтов."
        exit 1
    fi
else
    cat "$BACKUP" > "$NGINX_CONF"
    docker exec "$PROXY" nginx -s reload || true
    echo "конфиг не прошёл проверку — откатили на $BACKUP"
    exit 1
fi
