import { QueryCache, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createBrowserRouter, RouterProvider } from "react-router";
import { AdminLayout } from "@/components/AdminLayout";
import { ThemeProvider } from "@/components/theme";
import { Toaster } from "@/components/ui/sonner";
import { ApiError } from "@/lib/api";
import { lazy, Suspense, type ComponentType, type LazyExoticComponent } from "react";
import { Skeleton } from "@/components/ui/skeleton";
import { AdminLoginPage } from "@/pages/admin/AdminLogin";
import { NotFoundPage } from "@/pages/NotFound";
import { DashboardPage } from "@/pages/user/Dashboard";
import { LoginPage } from "@/pages/user/Login";

// Admin pages (and Recharts) load on demand: the user login page stays small.
function page<K extends string>(load: () => Promise<Record<K, ComponentType>>, name: K): LazyExoticComponent<ComponentType> {
  return lazy(() => load().then((m) => ({ default: m[name] })));
}
const OverviewPage = page(() => import("@/pages/admin/Overview"), "OverviewPage");
const UsersPage = page(() => import("@/pages/admin/Users"), "UsersPage");
const NewUserPage = page(() => import("@/pages/admin/NewUser"), "NewUserPage");
const AttemptsPage = page(() => import("@/pages/admin/Attempts"), "AttemptsPage");
const SettingsPage = page(() => import("@/pages/admin/Settings"), "SettingsPage");
const AuditPage = page(() => import("@/pages/admin/Audit"), "AuditPage");
const TestModePage = page(() => import("@/pages/admin/TestMode"), "TestModePage");
const RequestsPage = page(() => import("@/pages/admin/Requests"), "RequestsPage");
const EvalResultsPage = page(() => import("@/pages/admin/EvalResults"), "EvalResultsPage");

function Lazy({ C }: { C: LazyExoticComponent<ComponentType> }) {
  return (
    <Suspense fallback={<Skeleton className="h-64 w-full" />}>
      <C />
    </Suspense>
  );
}

// SPA paths never collide with API paths (/auth, /admin, ...): user pages at / and /konto,
// admin pages under /panel.
const router = createBrowserRouter([
  { path: "/", element: <LoginPage /> },
  { path: "/konto", element: <DashboardPage /> },
  { path: "/panel/login", element: <AdminLoginPage /> },
  {
    path: "/panel",
    element: <AdminLayout />,
    children: [
      { index: true, element: <Lazy C={OverviewPage} /> },
      { path: "uzytkownicy", element: <Lazy C={UsersPage} /> },
      { path: "uzytkownicy/nowy", element: <Lazy C={NewUserPage} /> },
      { path: "wnioski", element: <Lazy C={RequestsPage} /> },
      { path: "proby", element: <Lazy C={AttemptsPage} /> },
      { path: "wyniki", element: <Lazy C={EvalResultsPage} /> },
      { path: "ustawienia", element: <Lazy C={SettingsPage} /> },
      { path: "dziennik", element: <Lazy C={AuditPage} /> },
      { path: "test", element: <Lazy C={TestModePage} /> },
    ],
  },
  { path: "*", element: <NotFoundPage /> },
]);

const queryClient = new QueryClient({
  queryCache: new QueryCache({
    onError: (err) => {
      // An admin session that expires mid-page sends the admin back to the login form.
      const path = window.location.pathname;
      if (err instanceof ApiError && err.status === 401 && path.startsWith("/panel") && path !== "/panel/login") {
        void router.navigate("/panel/login");
      }
    },
  }),
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      refetchOnWindowFocus: false,
      retry: (count, err) => !(err instanceof ApiError && err.status >= 400 && err.status < 500) && count < 2,
    },
  },
});

export function App() {
  return (
    <ThemeProvider>
      <QueryClientProvider client={queryClient}>
        <RouterProvider router={router} />
        <Toaster />
      </QueryClientProvider>
    </ThemeProvider>
  );
}
