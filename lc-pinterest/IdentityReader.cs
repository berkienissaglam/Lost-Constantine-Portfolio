using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

// Windows' bundled SQLite; production connections are strictly read-only.
public static class LCIdentityReader
{
    [DllImport("winsqlite3", CallingConvention = CallingConvention.Cdecl)]
    private static extern int sqlite3_open_v2([MarshalAs(UnmanagedType.LPUTF8Str)] string path, out IntPtr db, int flags, IntPtr vfs);
    [DllImport("winsqlite3", CallingConvention = CallingConvention.Cdecl)]
    private static extern int sqlite3_close(IntPtr db);
    [DllImport("winsqlite3", CallingConvention = CallingConvention.Cdecl)]
    private static extern int sqlite3_prepare_v2(IntPtr db, [MarshalAs(UnmanagedType.LPUTF8Str)] string sql, int length, out IntPtr stmt, IntPtr tail);
    [DllImport("winsqlite3", CallingConvention = CallingConvention.Cdecl)]
    private static extern int sqlite3_bind_text(IntPtr stmt, int index, [MarshalAs(UnmanagedType.LPUTF8Str)] string value, int length, IntPtr destructor);
    [DllImport("winsqlite3", CallingConvention = CallingConvention.Cdecl)]
    private static extern int sqlite3_step(IntPtr stmt);
    [DllImport("winsqlite3", CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr sqlite3_column_text(IntPtr stmt, int index);
    [DllImport("winsqlite3", CallingConvention = CallingConvention.Cdecl)]
    private static extern int sqlite3_finalize(IntPtr stmt);
    [DllImport("winsqlite3", CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr sqlite3_errmsg(IntPtr db);

    private static string ReadUtf8(IntPtr pointer)
    {
        if (pointer == IntPtr.Zero) return null;
        int length = 0;
        while (Marshal.ReadByte(pointer, length) != 0) length++;
        var bytes = new byte[length];
        Marshal.Copy(pointer, bytes, 0, length);
        return Encoding.UTF8.GetString(bytes);
    }

    private static void Check(int rc, IntPtr db)
    {
        if (rc != 0) throw new InvalidOperationException("Identity SQLite: " + ReadUtf8(sqlite3_errmsg(db)));
    }

    public static string[][] Read(string path, string category, string processingId)
    {
        IntPtr db = IntPtr.Zero, stmt = IntPtr.Zero;
        try
        {
            Check(sqlite3_open_v2(path, out db, 1 /* SQLITE_OPEN_READONLY */, IntPtr.Zero), db);
            Check(sqlite3_prepare_v2(db, "SELECT source,digest FROM products WHERE category=? AND product=?", -1, out stmt, IntPtr.Zero), db);
            Check(sqlite3_bind_text(stmt, 1, category, -1, new IntPtr(-1)), db);
            Check(sqlite3_bind_text(stmt, 2, processingId, -1, new IntPtr(-1)), db);
            var rows = new List<string[]>();
            int rc;
            while ((rc = sqlite3_step(stmt)) == 100 /* SQLITE_ROW */)
                rows.Add(new[] { ReadUtf8(sqlite3_column_text(stmt, 0)), ReadUtf8(sqlite3_column_text(stmt, 1)) });
            if (rc != 101 /* SQLITE_DONE */) Check(rc, db);
            return rows.ToArray();
        }
        finally
        {
            if (stmt != IntPtr.Zero) sqlite3_finalize(stmt);
            if (db != IntPtr.Zero) sqlite3_close(db);
        }
    }
}
