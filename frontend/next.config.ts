import type { NextConfig } from "next";

// Интерфейс сервиса. Поставляется не отдельным сервером, а статическими
// файлами, которые отдаёт тот же FastAPI: у заказчика в закрытом контуре не
// нужен ни Node, ни второй процесс.
//
// Next 16 не допускает перенаправлений (rewrites) при статическом экспорте —
// даже в режиме разработки. Поэтому два режима:
//   next dev   — перенаправляет /api и прочие адреса сервиса на FastAPI;
//   next build — статический экспорт в out/, без перенаправлений: в поставке
//                страницы и API и так отдаются одним сервером.
//
// Единое приложение (src/niokr/api/main.py) живёт на порту 8000, поэтому
// дефолтный API_ORIGIN изменён на 8000. Для логотипов API в корне, для лиц
// — под /faces/api; маршруты не пересекаются.
const API_ORIGIN = process.env.NIOKR_API_ORIGIN ?? "http://127.0.0.1:8000";
const isBuild = process.env.NODE_ENV === "production";

const basePath = "/app";

const nextConfig: NextConfig = isBuild
  ? {
      output: "export",
      basePath,
      // /app/dataset/ → out/dataset/index.html: так каталог отдаётся
      // StaticFiles без отдельной настройки маршрутов.
      trailingSlash: true,
      images: { unoptimized: true },
    }
  : {
      basePath,
      // Без trailingSlash: иначе next dev перенаправляет /api/x → /api/x/
      // раньше, чем срабатывает перенаправление на FastAPI, а у того маршруты
      // без косой черты в конце. Для экспорта (выше) она нужна, здесь — нет.
      images: { unoptimized: true },
      // Загрузки идут в сервис напрямую, а не через перенаправление ниже:
      // Next держит тело перенаправляемого запроса в памяти и обрезает его на
      // 10 МБ, а архив с фото бывает в гигабайты. Сервис при этом надо
      // запускать с NIOKR_CORS_ORIGINS=http://localhost:3000
      // (см. README).
      env: { NEXT_PUBLIC_UPLOAD_ORIGIN: API_ORIGIN },
      // Голый корень (localhost:3000/) иначе отвечает 404 — basePath сдвигает
      // все страницы под /app, а сам корень в него не входит. В поставке то
      // же самое делает редирект FastAPI (api/main.py), здесь — для разработки.
      async redirects() {
        return [{ source: "/", destination: "/app/", basePath: false, permanent: false }];
      },
      async rewrites() {
        return [
          // basePath: false — адреса API не под /app, а в корне, как у сервиса.
          { source: "/api/:path*", destination: `${API_ORIGIN}/api/:path*`, basePath: false },
          { source: "/classes/:path*", destination: `${API_ORIGIN}/classes/:path*`, basePath: false },
          { source: "/classes", destination: `${API_ORIGIN}/classes`, basePath: false },
          { source: "/detect/:path*", destination: `${API_ORIGIN}/detect/:path*`, basePath: false },
          { source: "/jobs/:path*", destination: `${API_ORIGIN}/jobs/:path*`, basePath: false },
          { source: "/brand-exposure/:path*", destination: `${API_ORIGIN}/brand-exposure/:path*`, basePath: false },
          { source: "/health", destination: `${API_ORIGIN}/health`, basePath: false },
          // Раздел лиц: его маршруты в сервисе под префиксом /faces.
          { source: "/faces/api/:path*", destination: `${API_ORIGIN}/faces/api/:path*`, basePath: false },
          { source: "/faces/demo/:path*", destination: `${API_ORIGIN}/faces/demo/:path*`, basePath: false },
        ];
      },
    };

export default nextConfig;
